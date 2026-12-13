"""Recherche hybride : BM25 + dense, fusionnés par Reciprocal Rank Fusion.

RRF(d) = somme sur les listes L de 1 / (k + rang_L(d)), avec k = 60
(Cormack et al., 2009). Seuls les rangs comptent, pas les scores bruts,
ce qui évite de devoir normaliser BM25 et cosinus sur la même échelle.
"""
from src.bm25 import BM25
from src.chunking import load_chunks, passage_text
from src.dense import DenseIndex
from src.llm import chat

RRF_K = 60

REWRITE_PROMPT = """Translate the user's question about heart rhythm problems into a short English search
query for a medical leaflet database (NHS, MedlinePlus). Use standard English medical terms
(e.g. "Holter" -> "portable ECG monitor", "fibrillation atriale" -> "atrial fibrillation",
"anticoagulant" -> "anticoagulant blood thinner"). Output only the query, nothing else."""


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


class HybridRetriever:
    def __init__(self):
        self.chunks = load_chunks()
        self.bm25 = BM25([passage_text(c) for c in self.chunks])
        self.dense = DenseIndex(self.chunks)

    def rewrite(self, question: str) -> str:
        msg = chat([{"role": "system", "content": REWRITE_PROMPT}, {"role": "user", "content": question}])
        return msg.get("content", "").strip().splitlines()[0] if msg.get("content") else question

    def search(self, question: str, k: int = 5, depth: int = 30, reranker=None) -> dict:
        """reranker (niveau 3) : objet avec .rerank(question, textes) -> scores ; réordonne
        les `depth` premiers passages fusionnés avant de garder les k meilleurs."""
        query_en = self.rewrite(question)
        bm = self.bm25.search(query_en, depth)
        # la recherche dense reçoit la question d'origine ET la reformulation
        de = self.dense.search(question + "\n" + query_en, depth)
        fused = rrf([[i for i, _ in bm], [i for i, _ in de]])
        if reranker is not None:
            head = fused[:depth]
            ce = reranker.rerank(question + "\n" + query_en, [passage_text(self.chunks[i]) for i, _ in head])
            fused = sorted(head, key=lambda x: -ce[head.index(x)]) + fused[depth:]
        dense_score = dict(de)
        hits = [{**self.chunks[i], "rrf": round(s, 5), "cosine": round(dense_score.get(i, 0.0), 4)}
                for i, s in fused[:k]]
        docs = []  # documents distincts dans l'ordre de la fusion (pour le Recall@5)
        for i, _ in fused:
            d = self.chunks[i]["doc_id"]
            if d not in docs:
                docs.append(d)
        return {"query_en": query_en, "hits": hits, "docs": docs,
                "max_cosine": max(dense_score.values()) if dense_score else 0.0}
