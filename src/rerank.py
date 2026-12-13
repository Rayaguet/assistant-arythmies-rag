"""Reranking par cross-encoder (niveau 3).

Un cross-encoder lit la question et le passage ensemble et donne un score de
pertinence, plus précis que la similarité entre deux embeddings calculés
séparément, mais plus lent : on ne l'applique qu'aux 30 premiers passages de la
recherche hybride.

Modèle par défaut : BAAI/bge-reranker-v2-m3 (multilingue, question en français
et passages en anglais). Dépendance : sentence-transformers (pip install -r requirements-level3.txt).
"""
import os

RERANK_MODEL = os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")


class CrossEncoderReranker:
    def __init__(self, model: str = RERANK_MODEL):
        from sentence_transformers import CrossEncoder  # import tardif : seulement pour le niveau 3
        self.model_name = model
        self.model = CrossEncoder(model, max_length=512)

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self.model.predict([(query, t) for t in texts], batch_size=16)]
