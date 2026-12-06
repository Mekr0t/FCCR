r"""Validate two annotation sheets and compute PRIMARY-label agreement (docs/error_taxonomy.md section 5).

Usage (from the project root):
    .venv\Scripts\python.exe scripts\error_agreement.py --a annotations_A.csv --b annotations_B.csv [--names NAME_A NAME_B] [--out results\error_analysis\agreement.md]
    .venv\Scripts\python.exe scripts\error_agreement.py --validate-only --a annotations_A.csv

Each annotation file has the columns `case_id, primary, secondary, note` (docs/error_taxonomy.md section 4).
Both files must contain exactly the case ids of the sample (`results/error_analysis/sample_ids.json`, key `case_ids`),
each once. Notes are checked for length only and are never written to the report.

Committed output (ids and labels only): results/error_analysis/agreement.md.
Cohen's kappa is implemented here directly (no sklearn dependency).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import date

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Taxonomy precedence order (docs/error_taxonomy.md section 3); used for all sorted output.
LABELS = ("NEARDUP", "WEAK", "IMG", "TRUNC", "TRANS", "MULTI", "NUMDATE", "TOPIC", "OTHER")
TRACKS = ("mono", "cross")
NOTE_MAX_CHARS = 200
COLUMNS = ("case_id", "primary", "secondary", "note")
DEFAULT_SAMPLE = os.path.join(ROOT, "results", "error_analysis", "sample_ids.json")
DEFAULT_OUT = os.path.join(ROOT, "results", "error_analysis", "agreement.md")
EXIT_OK = 0
EXIT_INVALID = 1
NA = "n/a"


# --------------------------------------------------------------------------- parsing and validation

def parse_secondary(text):
    """Split a `;`-separated SECONDARY cell into normalised labels (empty items dropped)."""
    return [t.strip().upper() for t in (text or "").split(";") if t.strip()]


def load_sample(path):
    """Return the sample case ids (list) and the sample metadata dict from sample_ids.json."""
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    return list(meta["case_ids"]), meta


def read_annotations(path):
    """Read an annotation CSV into normalised records.

    Returns (records, problems). A record is a dict with keys case_id, row (1-based data row
    number), primary (upper case, stripped), secondary (list of normalised labels) and note.
    Problems are human-readable strings; an unreadable file or a missing column is reported
    as a problem and yields no records.
    """
    name = os.path.basename(path)
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            header = reader.fieldnames or []
            missing = [c for c in COLUMNS if c not in header]
            if missing:
                return [], [f"{name}: missing column(s): {', '.join(missing)}"]
            records = []
            for i, row in enumerate(reader, start=1):
                records.append({
                    "case_id": (row.get("case_id") or "").strip(),
                    "row": i,
                    "primary": (row.get("primary") or "").strip().upper(),
                    "secondary": parse_secondary(row.get("secondary")),
                    "note": row.get("note") or "",
                })
            return records, []
    except (OSError, UnicodeDecodeError) as e:
        return [], [f"{name}: cannot read file ({type(e).__name__})"]


def validate_records(records, sample_ids, name):
    """Return a list of problems for one annotation file; empty list means valid.

    Checks: every sample id present exactly once, no unknown ids, primary is a taxonomy label,
    secondary labels valid and not equal to the primary, note at most NOTE_MAX_CHARS.
    Labels in messages are truncated; note text is never echoed.
    """
    problems = []
    valid = set(LABELS)
    counts = {}
    for r in records:
        counts[r["case_id"]] = counts.get(r["case_id"], 0) + 1
    sample = set(sample_ids)
    for cid in sample_ids:
        if counts.get(cid, 0) == 0:
            problems.append(f"{name}: missing case id {cid}")
    for cid in sorted(counts):
        if cid not in sample:
            problems.append(f"{name}: case id not in sample: {cid[:40]}")
        elif counts[cid] > 1:
            problems.append(f"{name}: duplicate case id {cid} ({counts[cid]} rows)")
    for r in records:
        where = f"{name} row {r['row']} ({r['case_id'][:40]})"
        if r["primary"] not in valid:
            problems.append(f"{where}: primary {r['primary'][:20]!r} is not one of the {len(LABELS)} labels")
        for s in r["secondary"]:
            if s not in valid:
                problems.append(f"{where}: secondary {s[:20]!r} is not a label")
            elif s == r["primary"]:
                problems.append(f"{where}: primary {r['primary']} repeated in secondary")
        if len(r["note"]) > NOTE_MAX_CHARS:
            problems.append(f"{where}: note has {len(r['note'])} characters (max {NOTE_MAX_CHARS})")
    return problems


# --------------------------------------------------------------------------- agreement statistics

def cohen_kappa(pairs, labels=LABELS):
    """Observed agreement and Cohen's kappa for (a, b) label pairs.

    Returns (po, kappa). kappa is None when expected agreement is 1 (undefined).
    """
    n = len(pairs)
    if n == 0:
        return None, None
    po = sum(1 for a, b in pairs if a == b) / n
    pe = 0.0
    for lab in labels:
        pa = sum(1 for a, _ in pairs if a == lab) / n
        pb = sum(1 for _, b in pairs if b == lab) / n
        pe += pa * pb
    if abs(1.0 - pe) < 1e-12:
        return po, None
    return po, (po - pe) / (1.0 - pe)


def one_vs_rest_kappa(pairs, label):
    """Kappa for one category against all others (binary). None when undefined."""
    binary = [(a == label, b == label) for a, b in pairs]
    _, k = cohen_kappa(binary, labels=(True, False))
    return k


def confusion_matrix(pairs, labels=LABELS):
    """Rows = annotator A, columns = annotator B."""
    m = {a: {b: 0 for b in labels} for a in labels}
    for a, b in pairs:
        m[a][b] += 1
    return m


def track_of(case_id):
    return case_id.split(":", 1)[0]


def fmt_kappa(k):
    return NA if k is None else f"{k:.3f}"


def fmt_pct(x, n):
    return f"{100.0 * x / n:.1f}%" if n else NA


# --------------------------------------------------------------------------- report

def build_report(triples, names, a_name, b_name, sample_meta, date_str):
    """Markdown report. `triples` is a list of (case_id, label_a, label_b), one per sample case."""
    nm_a, nm_b = names
    trip = list(triples)
    p2 = [(a, b) for _, a, b in trip]
    n = len(trip)
    po, k = cohen_kappa(p2)
    lines = [
        "# S2-6b inter-annotator agreement (PRIMARY labels)",
        "",
        f"- Date: {date_str}",
        f"- Annotator A ({nm_a}) file: `{a_name}`",
        f"- Annotator B ({nm_b}) file: `{b_name}`",
        f"- Sample: `results/error_analysis/sample_ids.json`, protocol {sample_meta.get('protocol', NA)}, "
        f"split half `{sample_meta.get('split_half', NA)}`",
    ]
    runs = sample_meta.get("runs", {})
    for track in TRACKS:
        if track in runs:
            lines.append(f"- Run ({track}): `{runs[track]}`")
    lines += [
        f"- Cases: {n} (mono {sum(1 for c, _, _ in trip if track_of(c) == 'mono')}, "
        f"cross {sum(1 for c, _, _ in trip if track_of(c) == 'cross')})",
        "",
        "Labels are the PRIMARY label only; SECONDARY labels are not used for kappa (taxonomy section 3).",
        "",
        "## Overall agreement",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Observed agreement | {fmt_pct(sum(1 for a, b in p2 if a == b), n)} ({sum(1 for a, b in p2 if a == b)}/{n}) |",
        f"| Cohen's kappa | {fmt_kappa(k)} |",
        "",
        "## Agreement by track",
        "",
        "| Track | n | Observed agreement | Cohen's kappa |",
        "|---|---|---|---|",
    ]
    for track in TRACKS:
        sub = [(a, b) for c, a, b in trip if track_of(c) == track]
        spo, sk = cohen_kappa(sub)
        lines.append(f"| {track} | {len(sub)} | {'n/a' if spo is None else f'{100.0 * spo:.1f}%'} | {fmt_kappa(sk)} |")
    lines += [
        "",
        "## Per-category kappa (one-vs-rest)",
        "",
        f"| Category | {nm_a} positives | {nm_b} positives | Cohen's kappa |",
        "|---|---|---|---|",
    ]
    for lab in LABELS:
        pa = sum(1 for a, _ in p2 if a == lab)
        pb = sum(1 for _, b in p2 if b == lab)
        lines.append(f"| {lab} | {pa} | {pb} | {fmt_kappa(one_vs_rest_kappa(p2, lab))} |")
    lines += [
        "",
        "## Category frequencies",
        "",
        f"| Category | {nm_a} n | {nm_a} % | {nm_b} n | {nm_b} % |",
        "|---|---|---|---|---|",
    ]
    for lab in LABELS:
        ca = sum(1 for a, _ in p2 if a == lab)
        cb = sum(1 for _, b in p2 if b == lab)
        lines.append(f"| {lab} | {ca} | {fmt_pct(ca, n)} | {cb} | {fmt_pct(cb, n)} |")
    m = confusion_matrix(p2)
    lines += [
        "",
        f"## Confusion matrix (rows: {nm_a}, columns: {nm_b})",
        "",
        "| A \\ B | " + " | ".join(LABELS) + " |",
        "|---|" + "---|" * len(LABELS),
    ]
    for a in LABELS:
        lines.append(f"| {a} | " + " | ".join(str(m[a][b]) for b in LABELS) + " |")
    lines += ["", "## Disagreements by label pair", ""]
    any_dis = False
    for a in LABELS:
        for b in LABELS:
            if a == b:
                continue
            ids = sorted(c for c, la, lb in trip if la == a and lb == b)
            if ids:
                any_dis = True
                lines.append(f"- **{a} -> {b}** ({len(ids)}): " + ", ".join(f"`{i}`" for i in ids))
    if not any_dis:
        lines.append("None: all cases agree on the PRIMARY label.")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- main

def validate_only(path, sample_ids):
    records, problems = read_annotations(path)
    if not problems:
        problems = validate_records(records, sample_ids, os.path.basename(path))
    return problems


def main(argv=None):
    """Entry point. Returns the process exit code."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="annotation CSV of annotator A")
    ap.add_argument("--b", help="annotation CSV of annotator B (required unless --validate-only)")
    ap.add_argument("--names", nargs=2, metavar=("A", "B"), default=("A", "B"), help="display names")
    ap.add_argument("--sample", default=DEFAULT_SAMPLE)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--date", default=date.today().isoformat(), help="date written in the report header")
    ap.add_argument("--validate-only", action="store_true", help="check --a alone and exit; no agreement")
    args = ap.parse_args(argv)

    sample_ids, sample_meta = load_sample(args.sample)

    if args.validate_only:
        problems = validate_only(args.a, sample_ids)
        if problems:
            print(f"INVALID: {len(problems)} problem(s)", file=sys.stderr)
            for p in problems:
                print(f"  - {p}", file=sys.stderr)
            return EXIT_INVALID
        print(f"OK: {os.path.basename(args.a)} is valid ({len(sample_ids)} cases)")
        return EXIT_OK

    if not args.b:
        ap.error("--b is required unless --validate-only is given")

    recs_a, prob_a = read_annotations(args.a)
    recs_b, prob_b = read_annotations(args.b)
    problems = prob_a + prob_b
    if not prob_a:
        problems += validate_records(recs_a, sample_ids, os.path.basename(args.a))
    if not prob_b:
        problems += validate_records(recs_b, sample_ids, os.path.basename(args.b))
    if problems:
        print(f"INVALID: {len(problems)} problem(s); no agreement computed", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return EXIT_INVALID

    by_a = {r["case_id"]: r for r in recs_a}
    by_b = {r["case_id"]: r for r in recs_b}
    triples = [(cid, by_a[cid]["primary"], by_b[cid]["primary"]) for cid in sorted(sample_ids)]
    text = build_report(triples, tuple(args.names), os.path.basename(args.a),
                        os.path.basename(args.b), sample_meta, args.date)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    po, k = cohen_kappa([(a, b) for _, a, b in triples])
    print(f"n={len(triples)} observed={po:.3f} kappa={fmt_kappa(k)}")
    print(f"Wrote {args.out}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
