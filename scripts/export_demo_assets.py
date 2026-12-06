"""Export the derived, text-free assets of the public demo (issue #13).

Usage:
    python scripts/export_demo_assets.py [--split-dir data/raw/semeval2025_task7_data/test_set]
                                         [--emb-dir cache/intfloat--multilingual-e5-large/test_set/eng]
                                         [--out cache/demo]

Reads the cached passage embeddings of the crosslingual pool and the fact-check table, and writes to --out
(gitignored, never committed):
  emb.npy        float16, L2-normalised, rows aligned with ids.npy
  ids.npy        fact_check_id
  meta.jsonl     one line per id: {id, date, url, lang}   (NO claim/title text)
  manifest.json  model, prefix, n, dim, created, sha256 of each file
Only counts are printed.
"""

import argparse
import collections
import datetime
import hashlib
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

from src.data import load_split  # noqa: E402
from src.temporal import earliest_timestamp  # noqa: E402

META_COLUMNS = ("id", "date", "url", "lang")
DEFAULT_SPLIT_DIR = os.path.join(REPO, "data", "raw", "semeval2025_task7_data", "test_set")
DEFAULT_EMB_DIR = os.path.join(REPO, "cache", "intfloat--multilingual-e5-large", "test_set", "eng")
DEFAULT_OUT = os.path.join(REPO, "cache", "demo")


def first_url(instances):
    """First public http(s) URL of a parsed `instances` cell, else None."""
    if not isinstance(instances, (list, tuple)):
        return None
    for inst in instances:
        if isinstance(inst, (list, tuple)) and len(inst) > 1 and isinstance(inst[1], str):
            u = inst[1].strip()
            if u.lower().startswith(("http://", "https://")):
                return u
    return None


def first_lang(claim):
    """Language code of the first entry of a translated-text tuple's language list, else None."""
    if not isinstance(claim, (list, tuple)) or len(claim) < 3 or not claim[2]:
        return None
    langs = claim[2]
    if isinstance(langs[0], str):  # flat (lang, confidence) pair
        return langs[0] or None
    first = langs[0]
    if isinstance(first, (list, tuple)) and first and isinstance(first[0], str):
        return first[0] or None
    return None


def earliest_date(instances):
    """Earliest valid instance date as an ISO date string (UTC), else None."""
    ts = earliest_timestamp(instances, "min")
    if ts is None:
        return None
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).date().isoformat()


def build_meta(fcs_df, ids):
    """List of {id, date, url, lang} records aligned with `ids`; only derived fields, never text."""
    rows = []
    for i in ids:
        i = int(i)
        if i in fcs_df.index:
            r = fcs_df.loc[i]
            rows.append({"id": i, "date": earliest_date(r["instances"]), "url": first_url(r["instances"]),
                         "lang": first_lang(r["claim"])})
        else:
            rows.append({"id": i, "date": None, "url": None, "lang": None})
    return rows


def check_no_text(rows):
    """Assert the records carry exactly the allowed columns with short, non-prose values."""
    for r in rows:
        assert tuple(r) == META_COLUMNS, f"unexpected columns: {tuple(r)}"
        assert isinstance(r["id"], int)
        assert r["date"] is None or (isinstance(r["date"], str) and len(r["date"]) == 10)
        assert r["lang"] is None or (isinstance(r["lang"], str) and len(r["lang"]) <= 8 and " " not in r["lang"])
        assert r["url"] is None or (isinstance(r["url"], str) and r["url"].startswith(("http://", "https://")))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_embeddings(emb, ids, meta):
    assert emb.dtype == np.float16, emb.dtype
    assert emb.ndim == 2 and emb.shape[0] == len(ids) == meta["n"] and emb.shape[1] == meta["dim"]
    assert meta["prefix"] == "passage: " and meta["model"] == "intfloat/multilingual-e5-large"
    assert len(set(ids.tolist())) == len(ids), "duplicate ids"
    rng = np.random.default_rng(0)
    sample = emb[rng.choice(len(emb), size=min(5000, len(emb)), replace=False)].astype(np.float32)
    norms = np.linalg.norm(sample, axis=1)
    assert np.all(np.isfinite(sample)) and np.abs(norms - 1).max() < 5e-3, f"not normalised: {norms.min()}..{norms.max()}"
    return float(norms.min()), float(norms.max())


def export(fcs_df, emb, ids, meta, out):
    os.makedirs(out, exist_ok=True)
    rows = build_meta(fcs_df, ids)
    check_no_text(rows)
    np.save(os.path.join(out, "emb.npy"), np.ascontiguousarray(emb, dtype=np.float16))
    np.save(os.path.join(out, "ids.npy"), np.asarray(ids, dtype=np.int64))
    with open(os.path.join(out, "meta.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    files = ("emb.npy", "ids.npy", "meta.jsonl")
    manifest = {
        "model": meta["model"], "prefix": meta["prefix"], "n": int(len(ids)), "dim": int(emb.shape[1]),
        "dtype": "float16", "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "sha256": {n: sha256(os.path.join(out, n)) for n in files},
    }
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return rows, manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split-dir", default=DEFAULT_SPLIT_DIR)
    ap.add_argument("--emb-dir", default=DEFAULT_EMB_DIR)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)

    with open(os.path.join(a.emb_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    emb = np.load(os.path.join(a.emb_dir, "emb.npy"), mmap_mode="r")
    ids = np.load(os.path.join(a.emb_dir, "ids.npy"))
    nmin, nmax = check_embeddings(emb, ids, meta)
    _, fcs_df, tasks, _ = load_split(a.split_dir)
    pool = set(int(x) for x in tasks["crosslingual"]["fact_checks"])
    assert pool == set(ids.tolist()), "cached ids differ from the crosslingual test pool"

    rows, manifest = export(fcs_df, emb, ids, meta, a.out)
    n = len(rows)
    langs = collections.Counter(r["lang"] or "none" for r in rows)
    print(f"rows: {n}  dim: {manifest['dim']}  norm range (sample): {nmin:.4f}..{nmax:.4f}")
    print(f"with URL: {100 * sum(r['url'] is not None for r in rows) / n:.2f}%")
    print(f"with date: {100 * sum(r['date'] is not None for r in rows) / n:.2f}%")
    print("top languages:", ", ".join(f"{k}={v}" for k, v in langs.most_common(10)))
    print("written to", a.out)


if __name__ == "__main__":
    main()
