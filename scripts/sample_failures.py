r"""Draw the S2-6 failure sample (docs/error_taxonomy.md section 6) and prepare local annotation sheets.

Usage (from the project root):
    .venv\Scripts\python.exe scripts\sample_failures.py [--mono-run NAME] [--cross-run NAME]

Committed output (ids only): results/error_analysis/sample_ids.json.
Local output (dataset text, gitignored, never commit or share outside the team):
data/error_analysis/{export.jsonl, export.md, annotator_A.csv, annotator_B.csv}.

Only analysis-half post ids are used; held-out ids are read solely to assert that none enters an output.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

SEED = "20261127"
TARGET = 180
MIN_PER_STRATUM = 10
PROTOCOL_VERSION = "1.2"
MAX_TOKENS = 512
TRUNC_DEF = (
    'n_tokens = token count of "query: " + both-text (original + English + OCR) with <s>/</s> included, '
    "from cache/intfloat--multilingual-e5-large/train_dev_sets/both_posts/ntok.npy; truncated = n_tokens > 512"
)
DEFAULT_MONO = "temporal_mono_dev_rrfB_llr_l0.1"
DEFAULT_CROSS = "temporal_cross_dev_rrfB_llr_l0.3"
SPLIT_FILE = "configs/splits/dev_error_analysis_split.json"
DEFAULT_DIR = os.path.join(ROOT, "data", "raw", "semeval2025_task7_data", "train_dev_sets")
NTOK_DIR = os.path.join(ROOT, "cache", "intfloat--multilingual-e5-large", "train_dev_sets", "both_posts")
SHEET_COLUMNS = ["case_id", "primary", "secondary", "note"]


# --------------------------------------------------------------------------- pure logic

def allocate_quotas(failures, target=TARGET, minimum=MIN_PER_STRATUM):
    """Quotas per stratum {name: q} summing to exactly `target` (or all failures if F <= target).

    Rule of docs/error_taxonomy.md section 6: minimum min(10, F_s); then largest-remainder
    allocation of the remaining slots proportional to F_s (ties: ascending stratum name), each
    addition capped by spare capacity; slots lost to capping are redistributed over strata with
    spare capacity until everything is allocated or no spare capacity is left.
    """
    f = dict(failures)
    total = sum(f.values())
    if total <= target:
        return f
    q = {s: min(minimum, n) for s, n in f.items()}
    remaining = target - sum(q.values())
    first = True
    while remaining > 0:
        names = sorted(s for s in f if first or f[s] - q[s] > 0)
        if not any(f[s] - q[s] > 0 for s in names):
            break
        weight = sum(f[s] for s in names)
        floors = {s: remaining * f[s] // weight for s in names}
        rems = {s: remaining * f[s] % weight for s in names}
        extra = remaining - sum(floors.values())
        for s in sorted(names, key=lambda s: (-rems[s], s))[:extra]:
            floors[s] += 1
        lost = 0
        for s in names:
            add = min(floors[s], f[s] - q[s])
            lost += floors[s] - add
            q[s] += add
        remaining = lost
        first = False
    return q


def draw_sample(failed_ids, quota, stratum):
    """Sorted failed ids, then random.Random('<seed>:sample:<stratum>').sample(quota)."""
    ids = sorted(failed_ids)
    return random.Random(f"{SEED}:sample:{stratum}").sample(ids, quota)


def assert_no_heldout(ids, heldout, what):
    bad = set(map(int, ids)) & set(map(int, heldout))
    if bad:
        raise AssertionError(f"{len(bad)} held-out post id(s) in {what}")


def case_id(track, post_id):
    return f"{track}:{int(post_id)}"


def find_failures(preds, gold, post_ids, k=10):
    """Post ids (from `post_ids` only) with no gold fact-check in the top k of preds."""
    out = []
    for p in post_ids:
        g = {int(x) for x in gold[str(p)]}
        if not g & {int(x) for x in preds[str(p)][:k]}:
            out.append(int(p))
    return out


def shuffled_order(case_ids):
    ids = sorted(case_ids)
    random.Random(f"{SEED}:order").shuffle(ids)
    return ids


# --------------------------------------------------------------------------- text export

def _pair(t):
    if not t:
        return "", ""
    return (t[0] or "") if len(t) > 0 else "", (t[1] or "") if len(t) > 1 else ""


def _join(parts):
    return " || ".join(p for p in parts if p)


def post_fields(row):
    o, e = _pair(row["text"])
    ocr = row["ocr"] or []
    oo = _join(_pair(t)[0] for t in ocr)
    oe = _join(_pair(t)[1] for t in ocr)
    return {
        "post_text_original": o,
        "post_text_english": e,
        "ocr_present": "yes" if (oo or oe) else "no",
        "ocr_original": oo,
        "ocr_english": oe,
    }


def fc_fields(fc_id, fcs):
    if fc_id not in fcs.index:
        raise KeyError(f"fact-check {fc_id} not in the dev fact-check table")
    row = fcs.loc[fc_id]
    co, ce = _pair(row["claim"])
    to, te = _pair(row["title"])
    return {"fact_check_id": int(fc_id), "claim_original": co, "claim_english": ce, "title_original": to, "title_english": te}


def write_md(path, cases):
    lines = [
        "# S2-6 annotation export (LOCAL ONLY, contains dataset text: never commit or share outside the team)",
        "",
        f"Protocol: docs/error_taxonomy.md v{PROTOCOL_VERSION}. Token count / truncated: {TRUNC_DEF}.",
        "",
    ]
    for c in cases:
        lines += [
            f"## {c['case_id']}",
            "",
            f"- language: {c['language']} | stratum: {c['stratum']} | truncated: {c['truncated']} | n_tokens: {c['n_tokens']}",
            f"- OCR present: {c['ocr_present']}",
            "",
            f"**Post (original):** {c['post_text_original']}",
            "",
            f"**Post (English):** {c['post_text_english']}",
            "",
            f"**OCR (original):** {c['ocr_original']}",
            "",
            f"**OCR (English):** {c['ocr_english']}",
            "",
            "**Gold fact-check(s):**",
        ]
        for g in c["gold"]:
            lines.append(f"- [{g['fact_check_id']}] claim: {g['claim_original']} / {g['claim_english']} | title: {g['title_original']} / {g['title_english']}")
        lines += ["", "**System top 10:**"]
        for r in c["top10"]:
            lines.append(f"{r['rank']}. [{r['fact_check_id']}] claim: {r['claim_original']} / {r['claim_english']} | title: {r['title_original']} / {r['title_english']}")
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- main

def main():
    import numpy as np

    from src.data import eval_units, load_reference, load_split, post_language

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mono-run", default=DEFAULT_MONO)
    ap.add_argument("--cross-run", default=DEFAULT_CROSS)
    ap.add_argument("--split-dir", default=DEFAULT_DIR)
    ap.add_argument("--split-file", default=os.path.join(ROOT, SPLIT_FILE))
    ap.add_argument("--out-ids", default=os.path.join(ROOT, "results", "error_analysis", "sample_ids.json"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data", "error_analysis"))
    args = ap.parse_args()

    with open(args.split_file, encoding="utf-8") as f:
        split = json.load(f)
    analysis = {int(p) for p in split["analysis"]}
    heldout = {int(p) for p in split["heldout"]}
    assert not analysis & heldout

    runs = {"mono": args.mono_run, "cross": args.cross_run}
    preds = {}
    for track, run in runs.items():
        with open(os.path.join(ROOT, "results", run, "predictions.json"), encoding="utf-8") as f:
            preds[track] = json.load(f)

    # failures, restricted to analysis-half posts BEFORE any further use
    failed = {}  # stratum -> (track, [post ids])
    gold = {}
    for track, name in (("mono", "monolingual"), ("cross", "crosslingual")):
        gold[track] = load_reference(args.split_dir, name)
        for unit in eval_units(args.split_dir, name, "dev"):
            ids = sorted(p for p in unit["post_ids"] if p in analysis)
            failed[unit["lang"]] = (track, find_failures(preds[track], gold[track], ids))
    f_counts = {s: len(v[1]) for s, v in failed.items()}
    quotas = allocate_quotas(f_counts)

    sampled = {s: sorted(draw_sample(failed[s][1], quotas[s], s)) for s in sorted(failed)}
    for s, ids in sampled.items():
        assert_no_heldout(ids, heldout, f"sample of {s}")
    cases = [(failed[s][0], p, s) for s in sorted(sampled) for p in sampled[s]]
    all_ids = [case_id(t, p) for t, p, _ in cases]
    assert len(all_ids) == len(set(all_ids))
    assert len(all_ids) == min(TARGET, sum(f_counts.values()))

    # token counts (read-only cache), fail clearly if a sampled post is missing
    ids_arr = np.load(os.path.join(NTOK_DIR, "ids.npy"))
    ntok_arr = np.load(os.path.join(NTOK_DIR, "ntok.npy"))
    ntok = {int(i): int(n) for i, n in zip(ids_arr, ntok_arr)}
    missing = sorted({p for _, p, _ in cases} - set(ntok))
    if missing:
        sys.exit(f"{len(missing)} sampled post(s) missing from the token-count cache, e.g. ids {missing[:5]}")

    posts, fcs, _, _ = load_split(args.split_dir)
    export = {}
    for track, p, s in cases:
        cid = case_id(track, p)
        row = posts.loc[p]
        export[cid] = {
            "case_id": cid,
            "track": track,
            "stratum": s,
            "language": s if track == "mono" else post_language(row),
            "truncated": ntok[p] > MAX_TOKENS,
            "n_tokens": ntok[p],
            **post_fields(row),
            "gold": [fc_fields(int(g), fcs) for g in gold[track][str(p)]],
            "top10": [{"rank": r + 1, **fc_fields(int(g), fcs)} for r, g in enumerate(preds[track][str(p)][:10])],
        }
    order = shuffled_order(export)
    assert_no_heldout([c.split(":")[1] for c in order], heldout, "export")

    # committed ids-only file
    ids_doc = {
        "protocol": f"docs/error_taxonomy.md v{PROTOCOL_VERSION} section 6",
        "runs": runs,
        "split_file": SPLIT_FILE,
        "split_half": "analysis",
        "seed": SEED,
        "target": TARGET,
        "min_per_stratum": MIN_PER_STRATUM,
        "truncated_definition": TRUNC_DEF,
        "export_order": f"cases shuffled with random.Random('{SEED}:order') over the sorted case ids",
        "strata": {s: {"F": f_counts[s], "q": quotas[s], "track": failed[s][0]} for s in sorted(failed)},
        "total_failures": sum(f_counts.values()),
        "total_cases": len(all_ids),
        "case_ids": all_ids,
    }
    Path(args.out_ids).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_ids).write_text(json.dumps(ids_doc, indent=1) + "\n", encoding="utf-8")

    # local-only files
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ordered = [export[c] for c in order]
    with open(out / "export.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"header": TRUNC_DEF, "protocol": PROTOCOL_VERSION, "local_only": True}) + "\n")
        for rec in ordered:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    write_md(out / "export.md", ordered)
    for name in ("A", "B"):
        with open(out / f"annotator_{name}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(SHEET_COLUMNS)
            for c in order:
                w.writerow([c, "", "", ""])

    print(f"{'stratum':<8}{'F_s':>6}{'q_s':>6}")
    for s in sorted(failed):
        print(f"{s:<8}{f_counts[s]:>6}{quotas[s]:>6}")
    print(f"total failures {sum(f_counts.values())}, cases {len(all_ids)}, truncated {sum(r['truncated'] for r in ordered)}")
    print(f"wrote {args.out_ids} and local files in {out}")


if __name__ == "__main__":
    main()
