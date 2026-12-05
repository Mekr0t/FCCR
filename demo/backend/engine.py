"""Search logic of the demo: text-free assets + a query encoder. Importable and testable with a fake encoder.

Assets (see scripts/export_demo_assets.py): emb.npy (fp16, L2-normalised, "passage: " prefix), ids.npy,
meta.jsonl ({id, date, url, lang}, no text) and manifest.json. Nothing here ever handles dataset text.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time

import numpy as np

MODEL_NAME = "intfloat/multilingual-e5-large"
QUERY_PREFIX = "query: "  # same as src/retrieval/dense.py
MAX_K = 20
RESULT_FIELDS = ("rank", "fact_check_id", "score", "date", "url", "lang")


class E5Encoder:
    """Query encoder: mE5 with the `query: ` prefix, normalised float32 vector. Model loaded lazily, once."""

    def __init__(self, model_name=MODEL_NAME, device=None, max_seq_length=512):
        self.model_name, self.device, self.max_seq_length = model_name, device, max_seq_length
        self._model = None
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self._model is None:
                import torch
                from sentence_transformers import SentenceTransformer

                if self.device is None:
                    self.device = os.environ.get("DEMO_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
                m = SentenceTransformer(self.model_name, device=self.device)
                if self.device == "cuda":
                    m = m.half()
                m.max_seq_length = self.max_seq_length
                m.eval()
                self._model = m
        return self._model

    def encode(self, text):
        import torch

        model = self.load()
        with self._lock, torch.inference_mode():
            e = model.encode([QUERY_PREFIX + text], convert_to_tensor=True, normalize_embeddings=False,
                             show_progress_bar=False)
            e = torch.nn.functional.normalize(e.float(), dim=-1)
        return e[0].cpu().numpy().astype(np.float32)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


class Assets:
    """In-memory pool: float32 normalised matrix, ids and per-id derived metadata."""

    def __init__(self, emb, ids, meta, model=MODEL_NAME):
        emb = np.ascontiguousarray(emb, dtype=np.float32)
        ids = np.asarray(ids, dtype=np.int64)
        if emb.ndim != 2 or not (len(emb) == len(ids) == len(meta)):
            raise ValueError("emb, ids and meta must have the same number of rows")
        if any(int(m["id"]) != int(i) for m, i in zip(meta, ids)):
            raise ValueError("meta rows are not aligned with ids")
        self.emb, self.ids, self.meta, self.model = emb, ids, meta, model
        self.dim = int(emb.shape[1])
        self._lang_rows = {}
        for r, m in enumerate(meta):
            self._lang_rows.setdefault(m.get("lang"), []).append(r)
        self._lang_rows = {k: np.asarray(v, dtype=np.int64) for k, v in self._lang_rows.items()}

    @property
    def n(self):
        return len(self.ids)

    def languages(self):
        """[(lang, count)] sorted by count, languages known only."""
        return sorted(((k, len(v)) for k, v in self._lang_rows.items() if k), key=lambda kv: (-kv[1], kv[0]))

    @classmethod
    def load(cls, directory, verify=True):
        with open(os.path.join(directory, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        if verify:
            for name, digest in manifest["sha256"].items():
                if _sha256(os.path.join(directory, name)) != digest:
                    raise ValueError(f"checksum mismatch for {name}")
        emb = np.load(os.path.join(directory, "emb.npy"))
        ids = np.load(os.path.join(directory, "ids.npy"))
        with open(os.path.join(directory, "meta.jsonl"), encoding="utf-8") as f:
            meta = [json.loads(line) for line in f]
        if manifest["prefix"] != "passage: " or emb.shape != (manifest["n"], manifest["dim"]):
            raise ValueError("manifest does not match the embeddings")
        return cls(emb, ids, meta, model=manifest["model"])


class SearchEngine:
    def __init__(self, assets, encoder):
        self.assets, self.encoder = assets, encoder

    def search(self, query, k=10, lang=None):
        """Top-k (<= MAX_K) results as dicts with RESULT_FIELDS, plus timings in ms. Cosine scores, best first."""
        k = max(1, min(int(k), MAX_K))
        a = self.assets
        t0 = time.perf_counter()
        q = np.asarray(self.encoder.encode(query), dtype=np.float32)
        t1 = time.perf_counter()
        scores = a.emb @ q
        if lang:
            rows = a._lang_rows.get(lang)
            if rows is None or not len(rows):
                return [], {"encode": round((t1 - t0) * 1000, 1), "search": round((time.perf_counter() - t1) * 1000, 1)}
            sub = scores[rows]
            kk = min(k, len(sub))
            top = rows[np.argpartition(-sub, kk - 1)[:kk]]
        else:
            kk = min(k, len(scores))
            top = np.argpartition(-scores, kk - 1)[:kk]
        top = top[np.lexsort((a.ids[top], -scores[top]))]  # score desc, id asc on ties
        results = []
        for rank, r in enumerate(top, start=1):
            m = a.meta[int(r)]
            results.append({"rank": rank, "fact_check_id": int(a.ids[r]), "score": round(float(scores[r]), 4),
                            "date": m.get("date"), "url": m.get("url"), "lang": m.get("lang")})
        t2 = time.perf_counter()
        return results, {"encode": round((t1 - t0) * 1000, 1), "search": round((t2 - t1) * 1000, 1)}
