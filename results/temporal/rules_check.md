# S2-12 Temporal signal: task-rules check (for the S2-5 temporal signal)

Done on 2026-12-02 by a research worker, using WebFetch and WebSearch only. Nothing was run on the dataset. Quotes are taken from fetch-tool summaries of the pages, not checked character by character against the source. Re-check the quotes marked "single fetch" against the PDF before citing them in the report.

## Sources checked

| Source | URL | Finding | Quote or "no statement found" |
|---|---|---|---|
| Codabench competition page (overview, evaluation, terms, rules tabs) | https://www.codabench.org/competitions/3737/ | Not readable. The HTML is a JS app and the fetch returned an empty page. | Could not fetch content |
| Codabench API, competition JSON | https://www.codabench.org/api/competitions/3737/ | Returned no readable content. | Not readable (not checked) |
| Codabench API, pages | https://www.codabench.org/api/competitions/3737/pages/ | Returned no readable content (no overview, evaluation, terms or rules tabs). | Not readable (not checked) |
| Task page | https://disai.eu/semeval-2025/ | Describes the `instances` field as metadata. Says nothing about whether it may be used. Rules are not stated. | Field description: "instances – Instances of the fact-check – a list of timestamps and URLs." Rules: "Choose your task: Monolingual or crosslingual." No statement found on data use or terms. |
| Official GitHub repo README | https://github.com/kinit-sk/semeval_2025 | Describes the sample-data fields, including timestamps. Says nothing about permitted use. The footer has Terms and Privacy links, but no terms text was returned. | Field description: "a list of timestamps and what were the social media platforms." Usage rules: no statement found. |
| Task overview paper, arXiv HTML (2505.10740v1) | https://arxiv.org/html/2505.10740v1 | This is the only source with an explicit rule. It has a dataset-format description and an ethics clause that limits external data. It does not say whether the dataset metadata may be used as model input. Single fetch. | Section 3.1, format: "The instances field is used to indicate the timestamp of the post and its social platform." (not confirmed verbatim in a second fetch: a grep of the HTML found no match, possibly because the sentence is split across tags) Ethical Considerations: "Participants were not allowed to use any external datasets other than the dataset prepared for the shared task." Also: "we still maintain the right to restrict the use of the shared task dataset." |
| Task paper, ACL Anthology (2025.semeval-1.323) | https://aclanthology.org/2025.semeval-1.323.pdf | The PDF could not be read. The fetch returned compressed bytes. The landing page at https://aclanthology.org/2025.semeval-1.323/ gave the title and authors only. | Could not fetch PDF text. Landing page: no statement found. |
| arXiv abstract page (2505.10740) | https://arxiv.org/abs/2505.10740 | Abstract only. The ethics and format sentences could not be confirmed here. | Not confirmed on this page. |

The overview paper's Section 3.1 says that "All posts in MultiClaim were published before 2023." It also says that the test posts run until March 2024 and the test claims until May 2024. These are dataset coverage facts, not usage rules.

## Participating teams using temporal metadata

- **NCL-AR** (SemEval-2025 proceedings, 2025.semeval-1.44, https://aclanthology.org/2025.semeval-1.44/). Used the post's upload time and each fact-check's Unix timestamp as filter features in a sieve filter. The abstract says the final filters are "based on the exact time frame in which the posts were uploaded online". This is the only system found that clearly uses timestamps as a ranking feature. Checked against the ACL landing page abstract, not the full text.
- **Duluth** (https://arxiv.org/html/2505.12616v1). Parses the `instances` string to extract URLs and timestamps (Section 4.2, step 1). Ranking uses similarity only: "The fact checks are then ranked by similarity score." Date is not used in ranking.
- **QUST_NLP** (https://aclanthology.org/2025.semeval-1.114/), **FactDebug** (https://aclanthology.org/2025.semeval-1.284/), **UWBa** (https://arxiv.org/pdf/2508.09517), **MultiMind** (https://arxiv.org/pdf/2512.20950), **Word2winners** (https://arxiv.org/pdf/2503.09011) and **fact check AI** (https://arxiv.org/pdf/2508.03475). No timestamp or date use found in the readable content. These PDFs could not be read as text, so this is not a full check. The ACL HTML pages for FactDebug and QUST_NLP were read as abstract and metadata only.

Searches run: the ACL Anthology SemEval-2025 proceedings index (no index page could be fetched); web searches for "timestamp", "publication date", "temporal" and "date feature" with "SemEval-2025 Task 7"; per-paper fetches of the system papers listed above. A full sweep of all 23 system papers was not done.

## Conclusion

The checked sources do not explicitly allow or forbid using the `instances` timestamps. The task overview's ethics section bans external datasets beyond the shared-task dataset. Timestamps are part of that dataset, so the ban probably does not cover them. That is an inference, and no source says it. The Codabench rules pages could not be read, so the official terms remain unchecked. At least one participating team (NCL-AR) used upload timestamps as a ranking filter, which shows the approach was used in the task, but it does not settle whether the rules allowed it.
