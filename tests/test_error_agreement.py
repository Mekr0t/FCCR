import csv
import json
import math

import pytest

from scripts.error_agreement import (
    LABELS,
    NOTE_MAX_CHARS,
    cohen_kappa,
    confusion_matrix,
    main,
    one_vs_rest_kappa,
    read_annotations,
    validate_records,
)

SAMPLE_IDS = ["mono:1", "mono:2", "cross:3", "cross:4"]


def write_sample(tmp_path, ids=SAMPLE_IDS):
    p = tmp_path / "sample_ids.json"
    p.write_text(json.dumps({"case_ids": ids, "protocol": "test", "runs": {"mono": "m", "cross": "c"}}), encoding="utf-8")
    return str(p)


def write_csv(tmp_path, name, rows):
    """rows: list of (case_id, primary, secondary, note)."""
    p = tmp_path / name
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "primary", "secondary", "note"])
        for r in rows:
            w.writerow(r)
    return str(p)


def good_rows(primaries_a=("TOPIC", "WEAK", "IMG", "NUMDATE")):
    return [(cid, p, "", "short paraphrase") for cid, p in zip(SAMPLE_IDS, primaries_a)]


# --------------------------------------------------------------------------- kappa

def test_kappa_2x2_hand_computed():
    # Pairs: P/P x4, P/Q x1, Q/P x1, Q/Q x4. n=10.
    # po = (4+4)/10 = 0.8. Marginals: A P=5, Q=5; B P=5, Q=5.
    # pe = 0.5*0.5 + 0.5*0.5 = 0.5. kappa = (0.8-0.5)/(1-0.5) = 0.6.
    pairs = [("P", "P")] * 4 + [("P", "Q")] + [("Q", "P")] + [("Q", "Q")] * 4
    po, k = cohen_kappa(pairs, labels=("P", "Q"))
    assert po == pytest.approx(0.8)
    assert k == pytest.approx(0.6)


def test_kappa_3label_hand_computed():
    # Confusion (rows A, cols B), order X, Y, Z, n=20:
    #   X: 4 1 0   (row 5)
    #   Y: 1 5 1   (row 7)
    #   Z: 0 1 7   (row 8)
    # po = (4+5+7)/20 = 0.8. Marginals equal the row sums (5, 7, 8) for both annotators.
    # pe = (5*5 + 7*7 + 8*8)/20^2 = 138/400 = 0.345.
    # kappa = (0.8 - 0.345) / (1 - 0.345) = 0.455 / 0.655 = 91/131.
    m = {"X": [4, 1, 0], "Y": [1, 5, 1], "Z": [0, 1, 7]}
    labs = ("X", "Y", "Z")
    pairs = [(a, labs[j]) for a in labs for j in range(3) for _ in range(m[a][j])]
    assert len(pairs) == 20
    po, k = cohen_kappa(pairs, labels=labs)
    assert po == pytest.approx(0.8)
    assert k == pytest.approx(91 / 131)
    # One-vs-rest for X: A positives 5, B positives 5, both-yes 4, both-no 14, n=20.
    # po = 18/20 = 0.9; pe = 0.25*0.25 + 0.75*0.75 = 0.625; kappa = 0.275/0.375 = 11/15.
    assert one_vs_rest_kappa(pairs, "X") == pytest.approx(11 / 15)


def test_perfect_agreement_is_one():
    pairs = [(l, l) for l in LABELS]
    po, k = cohen_kappa(pairs)
    assert po == 1.0
    assert k == pytest.approx(1.0)


def test_undefined_kappa_is_none_and_reported_na(tmp_path):
    # Every case is TOPIC for both annotators: pe = 1, so kappa is undefined.
    assert cohen_kappa([("TOPIC", "TOPIC")] * 3)[1] is None
    # A label absent from both annotators gives an undefined one-vs-rest kappa.
    assert one_vs_rest_kappa([("TOPIC", "TOPIC")] * 3, "OTHER") is None
    rows_a = [(c, "TOPIC", "", "") for c in SAMPLE_IDS]
    a = write_csv(tmp_path, "a.csv", rows_a)
    b = write_csv(tmp_path, "b.csv", rows_a)
    out = tmp_path / "agreement.md"
    assert main(["--a", a, "--b", b, "--sample", write_sample(tmp_path), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "| OTHER | 0 | 0 | n/a |" in text
    assert "| Cohen's kappa | n/a |" in text


# --------------------------------------------------------------------------- validation

def test_valid_file_has_no_problems(tmp_path):
    recs, probs = read_annotations(write_csv(tmp_path, "a.csv", good_rows()))
    assert probs == []
    assert validate_records(recs, SAMPLE_IDS, "a.csv") == []


def test_primary_normalised_case_and_whitespace(tmp_path):
    rows = [("mono:1", "  topic ", "", ""), ("mono:2", "weak", "img; ", ""), ("cross:3", "IMG", "", ""), ("cross:4", "other", "", "x")]
    recs, probs = read_annotations(write_csv(tmp_path, "a.csv", rows))
    assert probs == []
    assert [r["primary"] for r in recs] == ["TOPIC", "WEAK", "IMG", "OTHER"]
    assert recs[1]["secondary"] == ["IMG"]
    assert validate_records(recs, SAMPLE_IDS, "a.csv") == []


def test_validation_lists_every_problem(tmp_path):
    rows = [
        ("mono:1", "TOPIC", "", ""),
        ("mono:1", "WEAK", "", ""),          # duplicate
        ("cross:9", "IMG", "", ""),           # extra id
        ("cross:3", "FOO", "", ""),           # invalid primary
        ("cross:4", "TOPIC", "TOPIC", ""),    # primary repeated in secondary
        ("mono:2", "TOPIC", "", "x" * (NOTE_MAX_CHARS + 1)),  # long note
    ]
    recs, probs = read_annotations(write_csv(tmp_path, "a.csv", rows))
    problems = validate_records(recs, SAMPLE_IDS, "a.csv")
    text = "\n".join(problems)
    assert "duplicate case id mono:1" in text
    assert "case id not in sample: cross:9" in text
    assert "primary 'FOO' is not one of" in text
    assert "primary TOPIC repeated in secondary" in text
    assert f"note has {NOTE_MAX_CHARS + 1} characters" in text
    assert len(problems) == 5
    # Missing ids are checked on a separate file that only contains mono:1.
    recs2, _ = read_annotations(write_csv(tmp_path, "b.csv", [("mono:1", "TOPIC", "", "")]))
    missing = "\n".join(validate_records(recs2, SAMPLE_IDS, "b.csv"))
    assert "missing case id mono:2" in missing and "missing case id cross:4" in missing


def test_note_limit_boundary(tmp_path):
    ok = [("mono:1", "TOPIC", "", "x" * NOTE_MAX_CHARS)] + good_rows()[1:]
    recs, _ = read_annotations(write_csv(tmp_path, "ok.csv", ok))
    assert validate_records(recs, SAMPLE_IDS, "ok.csv") == []


def test_missing_column_reported(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("case_id,primary\nmono:1,TOPIC\n", encoding="utf-8")
    recs, probs = read_annotations(str(p))
    assert recs == [] and "missing column(s): secondary, note" in probs[0]


def test_validate_only_success_and_failure(tmp_path, capsys):
    s = write_sample(tmp_path)
    good = write_csv(tmp_path, "good.csv", good_rows())
    assert main(["--validate-only", "--a", good, "--sample", s]) == 0
    assert "OK" in capsys.readouterr().out
    bad = write_csv(tmp_path, "bad.csv", good_rows()[:3] + [("cross:4", "NOPE", "", "")])
    assert main(["--validate-only", "--a", bad, "--sample", s]) == 1
    err = capsys.readouterr().err
    assert "INVALID" in err and "NOPE" in err


def test_compute_refuses_invalid_file(tmp_path):
    s = write_sample(tmp_path)
    a = write_csv(tmp_path, "a.csv", good_rows())
    b = write_csv(tmp_path, "b.csv", good_rows()[:2])
    out = tmp_path / "agreement.md"
    assert main(["--a", a, "--b", b, "--sample", s, "--out", str(out)]) == 1
    assert not out.exists()


# --------------------------------------------------------------------------- report

def test_report_has_confusion_tracks_and_no_notes(tmp_path):
    secret = "SECRETNOTEMARKER"
    rows_a = [("mono:1", "TOPIC", "", secret), ("mono:2", "WEAK", "", ""), ("cross:3", "IMG", "", ""), ("cross:4", "TOPIC", "", "")]
    rows_b = [("mono:1", "NUMDATE", "", secret), ("mono:2", "WEAK", "", ""), ("cross:3", "IMG", "", ""), ("cross:4", "OTHER", "", "note")]
    a = write_csv(tmp_path, "annotations_A.csv", rows_a)
    b = write_csv(tmp_path, "annotations_B.csv", rows_b)
    out = tmp_path / "agreement.md"
    assert main(["--a", a, "--b", b, "--names", "Ann", "Ben", "--sample", write_sample(tmp_path),
                 "--out", str(out), "--date", "2026-12-05"]) == 0
    text = out.read_text(encoding="utf-8")
    assert secret not in text
    assert "annotations_A.csv" in text and "Ann" in text
    assert "## Confusion matrix (rows: Ann, columns: Ben)" in text
    # Row TOPIC, columns NEARDUP WEAK IMG TRUNC TRANS MULTI NUMDATE TOPIC OTHER: mono:1 -> NUMDATE, cross:4 -> OTHER.
    assert "| TOPIC | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 |" in text
    # Per-track split: mono has 2 cases, 1 agrees (WEAK) -> 50.0%; cross has 2 cases, 1 agrees -> 50.0%.
    assert "| mono | 2 | 50.0% | " in text
    assert "| cross | 2 | 50.0% | " in text
    assert "**TOPIC -> NUMDATE** (1): `mono:1`" in text
    assert "**TOPIC -> OTHER** (1): `cross:4`" in text


def test_report_is_deterministic(tmp_path):
    a = write_csv(tmp_path, "a.csv", good_rows())
    b = write_csv(tmp_path, "b.csv", good_rows(("TOPIC", "WEAK", "TOPIC", "NUMDATE")))
    s = write_sample(tmp_path)
    o1, o2 = tmp_path / "1.md", tmp_path / "2.md"
    main(["--a", a, "--b", b, "--sample", s, "--out", str(o1), "--date", "2026-12-05"])
    main(["--a", a, "--b", b, "--sample", s, "--out", str(o2), "--date", "2026-12-05"])
    assert o1.read_bytes() == o2.read_bytes()


def test_confusion_matrix_shape():
    m = confusion_matrix([("IMG", "WEAK"), ("IMG", "IMG")])
    assert set(m) == set(LABELS) and m["IMG"]["WEAK"] == 1 and m["IMG"]["IMG"] == 1
    assert all(math.isfinite(v) for row in m.values() for v in row.values())
