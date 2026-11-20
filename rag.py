"""DinoGPT RAG layer — reads dino_cache/*.txt (Wikipedia dumps), cleans,
chunks, embeds locally, and retrieves top-k context. No paid services.

Index files (gitignored, built on first run):
  dino_index.npz        — L2-normalized embeddings (N, D)
  dino_index_meta.json  — list of {source, title, text}

Embedding backend:
  1st choice: sentence-transformers/all-MiniLM-L6-v2 (local, free)
  fallback:   sklearn TF-IDF (offline, no download needed)
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "dino_cache"
INDEX_PATH = BASE_DIR / "dino_index.npz"
META_PATH = BASE_DIR / "dino_index_meta.json"
MODEL_NAME = "all-MiniLM-L6-v2"

# Sections that add noise to embeddings — drop them and everything after.
_NOISE_HEADERS = {
    "references",
    "footnotes",
    "external links",
    "see also",
    "notes",
    "bibliography",
    "further reading",
    "sources",
}

_HEADER_RE = re.compile(r"^=+\s*(.+?)\s*=+\s*$")
_CHUNK_SIZE = 800
_CHUNK_OVERLAP = 150

_model = None
_backend = None  # "sbert" | "tfidf"
_vectorizer = None


def _strip_noise(text: str) -> str:
    """Cut References/Footnotes/External links/See also sections."""
    lines = text.splitlines()
    kept: list[str] = []
    for line in lines:
        m = _HEADER_RE.match(line.strip())
        if m and m.group(1).strip().lower() in _NOISE_HEADERS:
            break
        kept.append(line)
    # Collapse 3+ blank lines, strip wiki-ish leftover markers.
    cleaned = "\n".join(kept)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def chunk_text(
    text: str, size: int = _CHUNK_SIZE, overlap: int = _CHUNK_OVERLAP
) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text) <= size:
        return [text] if text else []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + size
        if end < len(text):
            # Prefer to break on paragraph / sentence boundary.
            cut = text.rfind("\n\n", start, end)
            if cut == -1:
                cut = text.rfind(". ", start, end)
                end = cut + 1 if cut != -1 else end
            else:
                end = cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = max(end, start + 1)
        if start < len(text):
            start = max(0, start - overlap)
            if chunks and start >= len(text):
                break
    return chunks


def _load_backend():
    global _model, _backend, _vectorizer
    if _backend is not None:
        return _backend
    try:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(MODEL_NAME)
        _backend = "sbert"
    except Exception:
        _backend = "tfidf"  # offline fallback, no model download
    return _backend


def load_corpus() -> list[dict]:
    """Read every dino_cache/*.txt -> cleaned chunks with source metadata."""
    docs: list[dict] = []
    if not CACHE_DIR.is_dir():
        return docs
    for fp in sorted(CACHE_DIR.glob("*.txt")):
        try:
            raw = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        cleaned = _strip_noise(raw)
        if not cleaned:
            continue
        title = fp.stem
        for chunk in chunk_text(cleaned):
            docs.append({"source": fp.name, "title": title, "text": chunk})
    return docs


def build_index(force: bool = False) -> dict:
    """Embed corpus and persist to disk. Returns stats dict."""
    if INDEX_PATH.exists() and META_PATH.exists() and not force:
        return {
            "status": "exists",
            "chunks": len(json.loads(META_PATH.read_text(encoding="utf-8"))),
        }
    docs = load_corpus()
    if not docs:
        raise FileNotFoundError(f"No .txt files found in {CACHE_DIR}")
    backend = _load_backend()
    texts = [d["text"] for d in docs]
    if backend == "sbert":
        emb = _model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        emb = np.asarray(emb, dtype=np.float32)
        payload = {"embeddings": emb, "backend": np.array(["sbert"])}
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        global _vectorizer
        _vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
        mat = normalize(_vectorizer.fit_transform(texts))
        payload = {
            "embeddings": mat.toarray().astype(np.float32),
            "backend": np.array(["tfidf"]),
            "vocab": np.array(_vectorizer.get_feature_names_out()),
            "idf": _vectorizer.idf_.astype(np.float32),
        }
    np.savez_compressed(INDEX_PATH, **payload)
    META_PATH.write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")
    return {"status": f"built:{backend}", "chunks": len(docs), "backend": backend}


def _load_index():
    if not (INDEX_PATH.exists() and META_PATH.exists()):
        build_index()
    data = np.load(INDEX_PATH, allow_pickle=True)
    docs = json.loads(META_PATH.read_text(encoding="utf-8"))
    return data, docs


def _embed_query(query: str, data) -> np.ndarray:
    backend = str(data["backend"][0]) if "backend" in data else "sbert"
    if backend == "sbert":
        _load_backend()
        if _backend == "sbert":
            return np.asarray(
                _model.encode([query], normalize_embeddings=True), dtype=np.float32
            )[0]
        backend = "tfidf"  # sbert unavailable at query time -> fall through
    # TF-IDF path: rebuild vectorizer from stored vocab/idf
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    vocab = list(data["vocab"])
    vec = TfidfVectorizer(vocabulary=vocab, ngram_range=(1, 2))
    vec.idf_ = np.asarray(data["idf"], dtype=np.float64)
    q = normalize(vec.transform([query])).toarray().astype(np.float32)[0]
    return q


def retrieve(query: str, k: int = 4) -> list[dict]:
    """Return top-k chunks as {title, source, text, score}."""
    query = query.strip()
    if not query:
        return []
    data, docs = _load_index()
    emb = np.asarray(data["embeddings"], dtype=np.float32)
    q = _embed_query(query, data)
    if np.linalg.norm(q) == 0:
        return []
    scores = emb @ q
    k = min(k, len(docs))
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [
        {
            "title": docs[int(i)]["title"],
            "source": docs[int(i)]["source"],
            "text": docs[int(i)]["text"],
            "score": float(scores[int(i)]),
        }
        for i in idx
    ]


def index_stats() -> dict:
    if not (INDEX_PATH.exists() and META_PATH.exists()):
        n_files = len(list(CACHE_DIR.glob("*.txt"))) if CACHE_DIR.is_dir() else 0
        return {"indexed": False, "files": n_files}
    docs = json.loads(META_PATH.read_text(encoding="utf-8"))
    return {
        "indexed": True,
        "chunks": len(docs),
        "files": len({d["source"] for d in docs}),
    }
