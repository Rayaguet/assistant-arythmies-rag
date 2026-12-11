"""Recherche dense : embeddings des passages via Ollama (modèle multilingue).

Le modèle par défaut, bge-m3, est multilingue : une question en français peut
retrouver un passage en anglais sans traduction. Les vecteurs sont calculés
une fois et gardés dans data/index/ (non versionné).
"""
import hashlib
import json
import math
import os
import urllib.request
from pathlib import Path

from src.chunking import load_chunks, passage_text
from src.llm import OLLAMA_URL

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "data" / "index"
EMBED_MODEL = os.environ.get("EMBED_MODEL", "bge-m3")


def embed(texts: list[str], model: str = EMBED_MODEL) -> list[list[float]]:
    req = urllib.request.Request(f"{OLLAMA_URL}/api/embed",
                                 data=json.dumps({"model": model, "input": texts}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        vecs = json.loads(r.read())["embeddings"]
    return [normalize(v) for v in vecs]


def normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class DenseIndex:
    def __init__(self, chunks: list[dict] | None = None, model: str = EMBED_MODEL):
        self.chunks = chunks if chunks is not None else load_chunks()
        self.model = model
        texts = [passage_text(c) for c in self.chunks]
        key = hashlib.sha1((model + "\n".join(texts)).encode()).hexdigest()[:12]
        path = INDEX_DIR / f"{model.replace(':', '-')}_{key}.json"
        if path.exists():
            self.vecs = json.loads(path.read_text())
        else:
            INDEX_DIR.mkdir(parents=True, exist_ok=True)
            self.vecs = []
            for i in range(0, len(texts), 32):
                self.vecs += embed(texts[i:i + 32], model)
            path.write_text(json.dumps(self.vecs))

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        q = embed([query], self.model)[0]
        sc = [dot(q, v) for v in self.vecs]
        order = sorted(range(len(sc)), key=lambda i: -sc[i])
        return [(i, sc[i]) for i in order[:k]]
