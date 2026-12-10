"""Niveau 0 : le LLM seul, sans recherche documentaire ni outils.

Sert de point de comparaison : le modèle répond avec ses seules connaissances,
il ne peut donc ni citer de source ni appeler d'outil.
"""
from src.llm import MODEL_NAME, chat

SYSTEM = """Tu es un assistant d'information en français sur les troubles du rythme cardiaque
(fibrillation atriale, tachycardies, bradycardie, blocs, examens et traitements).
Règles :
- Tu donnes de l'information générale, claire et courte (5 à 8 phrases au plus).
- Tu ne poses jamais de diagnostic personnel et tu ne donnes jamais de dose personnalisée.
  Si la personne décrit un symptôme qu'elle vit, oriente-la vers un médecin, ou le 15 (ou le 112) en cas d'urgence.
- Si tu ne sais pas, ou si la question sort de ton domaine, dis-le clairement au lieu d'inventer.
- Si la question est ambiguë, pose une question pour la faire préciser.
Réponds toujours en français."""


def answer(question: str) -> dict:
    msg = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}])
    return {"answer": msg.get("content", ""), "retrieved": [], "citations": [], "tool_calls": []}


if __name__ == "__main__":
    import sys
    print(answer(" ".join(sys.argv[1:]) or "Qu'est-ce qu'une fibrillation atriale ?")["answer"])
