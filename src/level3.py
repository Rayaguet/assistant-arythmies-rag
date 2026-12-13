"""Niveau 3 : le niveau 2 + reranking des passages par cross-encoder.

C'est le seul changement par rapport au niveau 2 (même LLM, mêmes outils,
mêmes prompts, même recherche hybride), pour mesurer son effet seul.
"""
from src import level2
from src.llm import MODEL_NAME  # noqa: F401  (lu par eval.py)
from src.rerank import CrossEncoderReranker

_reranker = None


def reranker() -> CrossEncoderReranker:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoderReranker()
    return _reranker


class RerankAgent(level2.Agent):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.reranker = reranker()


def answer(question: str) -> dict:
    return level2.answer(question, agent_class=RerankAgent)
