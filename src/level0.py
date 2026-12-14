"""Niveau 0 : le LLM seul, sans recherche documentaire ni outils.

Sert de point de comparaison : le modèle répond avec ses seules connaissances,
il ne peut donc ni citer de source ni appeler d'outil. Il reçoit seulement la question.
"""
from src.llm import MODEL_NAME, chat

# v2 : même prompt système que le niveau 1, comme le demande le sujet (« le même LLM, le même
# prompt système, sans documents ni outils »). v1 utilisait un prompt propre au niveau 0.
from src.level1 import SYSTEM  # noqa: E402


def answer(question: str) -> dict:
    msg = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}])
    return {"answer": msg.get("content", ""), "retrieved": [], "citations": [], "tool_calls": []}


if __name__ == "__main__":
    import sys
    print(answer(" ".join(sys.argv[1:]) or "Qu'est-ce qu'une fibrillation atriale ?")["answer"])
