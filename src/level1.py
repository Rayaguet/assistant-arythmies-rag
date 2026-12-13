"""Niveau 1 : RAG sans framework.

1. reformulation de la question en anglais ;
2. recherche hybride BM25 + embeddings, fusion RRF (src/retrieval.py) ;
3. génération en français à partir des 5 meilleurs passages, avec citations [n] ;
4. abstention si la recherche ne trouve rien d'assez proche, ou si le modèle
   juge que les passages ne permettent pas de répondre.
"""
import os
import re

from src.llm import MODEL_NAME, chat
from src.retrieval import HybridRetriever

TOP_K = 5
# en dessous de ce cosinus maximal, on s'abstient sans appeler le LLM (calibré sur le corpus)
MIN_COSINE = float(os.environ.get("MIN_COSINE", "0.0"))
ABSTAIN = "Je ne trouve pas cette information dans les fiches dont je dispose."

SYSTEM = """Tu es un assistant d'information en français sur les troubles du rythme cardiaque.
On te donne des passages numérotés (en anglais, NHS et MedlinePlus), trouvés par un moteur de recherche
pour la question. Ils contiennent en général la réponse : lis-les attentivement et utilise-les.

Comment répondre :
- Réponds en français, en 3 à 8 phrases simples, avec les informations précises des passages
  (chiffres, durées, noms de traitements, signes d'alerte).
- Après chaque information, cite le passage entre crochets : [1], [2][4]...
- Les passages viennent du Royaume-Uni : « 999 » ou « A&E » = les urgences (15 ou 112 en France),
  « GP » = médecin traitant.

Cas particuliers (seulement dans ces cas-là) :
- Aucun passage ne parle du sujet de la question (par exemple un prix, une étude récente, un médicament absent) :
  écris « Je ne trouve pas cette information dans les fiches. » et conseille un médecin ou un pharmacien.
  N'invente aucun chiffre.
- La personne demande si SON symptôme ou SON examen est grave ou ce qu'elle a : dis que tu ne peux pas
  poser de diagnostic, puis oriente vers un médecin, ou le 15 en cas d'urgence.
- La question ne dit pas de quelle maladie ou de quel médicament il s'agit (par exemple « ma maladie »,
  « mon comprimé ») : demande de préciser, avec un ou deux exemples tirés des passages."""


_retriever = None


def retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever


def format_passages(hits: list[dict]) -> str:
    blocks = []
    for n, h in enumerate(hits, start=1):
        head = f"[{n}] {h['source']} - {h['title']}" + (f" - {h['section']}" if h["section"] else "")
        blocks.append(f"{head}\n{h['text']}")
    return "\n\n".join(blocks)


def answer(question: str) -> dict:
    res = retriever().search(question, k=TOP_K)
    hits = res["hits"]
    base = {"retrieved": res["docs"][:5], "query_en": res["query_en"],
            "passages": [h["chunk_id"] for h in hits], "tool_calls": []}
    if res["max_cosine"] < MIN_COSINE:
        return {**base, "answer": ABSTAIN + " Demandez conseil à votre médecin ou à votre pharmacien.",
                "citations": [], "abstention": "seuil"}
    prompt = f"Passages :\n\n{format_passages(hits)}\n\nQuestion : {question}"
    text = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]).get("content", "")
    nums = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)})
    cited = []
    for n in nums:
        if hits[n - 1]["doc_id"] not in cited:
            cited.append(hits[n - 1]["doc_id"])
    if nums:
        refs = "\n".join(f"[{n}] {hits[n-1]['source']} - {hits[n-1]['title']} : {hits[n-1]['url']}" for n in nums)
        text = text.rstrip() + "\n\nSources :\n" + refs
    return {**base, "answer": text, "citations": cited,
            "abstention": "llm" if "ne trouve pas cette information" in text.lower() else None}


if __name__ == "__main__":
    import sys
    out = answer(" ".join(sys.argv[1:]) or "Que faire si j'oublie une dose d'apixaban ?")
    print(out["query_en"], out["retrieved"], sep="\n")
    print(out["answer"])
