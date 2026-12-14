"""Niveau 2 : agent outillé (boucle d'appels d'outils via l'API « tools » d'Ollama).

L'agent choisit parmi 4 outils (src/tools.py). Il peut en enchaîner plusieurs
(ex. calculer le score CHA2DS2-VASc puis chercher dans les fiches).
noter_symptome n'est jamais exécuté directement : l'agent reçoit « en attente
de confirmation », demande à l'utilisateur, et l'écriture n'a lieu qu'avec
Agent.confirmer(True).
"""
import json
import re

from src import tools
from src.level1 import format_passages, retriever
from src.llm import MODEL_NAME, chat

MAX_STEPS = 6
TOP_K = 5

SYSTEM = """Tu es un assistant d'information en français sur les troubles du rythme cardiaque.
Tu disposes d'outils. Commence par appeler ceux dont la question a besoin (plusieurs si nécessaire).
Les passages renvoyés par rechercher_fiches (en anglais, NHS et MedlinePlus) contiennent en général
la réponse : utilise-les. Si tu ne cherches pas toi-même, l'application lancera la recherche pour toi.

Outils :
- calculer_cha2ds2_vasc : OBLIGATOIRE dès qu'on demande le score CHA2DS2-VASc ; ne le calcule jamais de tête.
  Mets true uniquement pour les facteurs écrits dans la question, false pour tous les autres.
  sexe : F pour une femme (« une femme », « ma mère »), M pour un homme.
- classer_frequence_cardiaque : OBLIGATOIRE dès qu'une fréquence au repos en bpm est donnée.
- noter_symptome : quand l'utilisateur demande d'enregistrer un épisode dans son journal.
- rechercher_fiches : pour toute information médicale (symptômes, examens, traitements, médicaments).

Comment répondre :
- En français, 3 à 8 phrases simples, avec les informations précises des passages et le résultat des outils.
- Cite les passages entre crochets : [1], [2][4]...
- « 999 » ou « A&E » = les urgences (15 ou 112 en France), « GP » = médecin traitant.
- Un score ou une classe de fréquence n'est pas un diagnostic : la décision de traitement revient au médecin.

Cas particuliers (seulement dans ces cas-là) :
- Aucun passage ne parle du sujet (prix, étude récente, médicament absent...) : écris
  « Je ne trouve pas cette information dans les fiches. » et conseille un médecin ou un pharmacien. N'invente rien.
- La personne demande si SON symptôme ou SON examen est grave : pas de diagnostic, oriente vers un médecin,
  ou le 15 en cas d'urgence.
- La question ne dit pas de quelle maladie ou de quel médicament il s'agit : demande de préciser.
- Quand noter_symptome répond « en attente de confirmation », récapitule l'épisode et demande de confirmer
  par oui ou non. Ne dis jamais que c'est enregistré avant la confirmation."""


class Agent:
    def __init__(self, model: str | None = None):
        self.model = model
        self.messages = [{"role": "system", "content": SYSTEM}]
        self.hits: list[dict] = []          # passages vus, numérotés globalement
        self.tool_calls: list[dict] = []
        self.retrieved: list[str] = []
        self.pending: dict | None = None     # noter_symptome en attente
        self.writes = 0
        self.reranker = None                 # niveau 3 : seul changement par rapport au niveau 2

    # ---- exécution des outils ----
    def _run_tool(self, name: str, args: dict):
        if name == "rechercher_fiches":
            res = retriever().search(str(args.get("question", "")), k=TOP_K, reranker=self.reranker)
            start = len(self.hits)
            new = res["hits"]
            self.hits += new
            for d in res["docs"]:
                if d not in self.retrieved:
                    self.retrieved.append(d)
            text = format_passages(new)
            # renumérote [1].. en [start+1]..
            text = re.sub(r"^\[(\d+)\]", lambda m: f"[{int(m.group(1)) + start}]", text, flags=re.M)
            return [h["chunk_id"] for h in new], text
        if name == "classer_frequence_cardiaque":
            label = tools.classer_frequence_cardiaque(args["bpm"])
            return label, f"{args['bpm']} bpm au repos : {label} (règle : < 60 bradycardie, 60-100 normale, > 100 tachycardie)."
        if name == "calculer_cha2ds2_vasc":
            missing = [a for a in ("age", "sexe") if a not in args or args[a] in ("", None)]
            if missing:
                return f"erreur: argument manquant {missing}", (
                    f"Argument manquant : {', '.join(missing)}. Déduis-le de la question "
                    "(sexe F pour une femme ou « ma mère », M pour un homme) et rappelle l'outil, "
                    "ou demande-le à l'utilisateur.")
            score = tools.calculer_cha2ds2_vasc(**{k: v for k, v in args.items() if k in (
                "age", "sexe", "insuffisance_cardiaque", "hypertension", "diabete", "avc_ait", "maladie_vasculaire")})
            return score, f"Score CHA2DS2-VASc = {score} (données utilisées : {json.dumps(args, ensure_ascii=False)})."
        if name == "noter_symptome":
            self.pending = args
            return "en_attente", "En attente de confirmation de l'utilisateur : rien n'a été écrit."
        raise ValueError(f"outil inconnu : {name}")

    def _searched(self) -> bool:
        return any(c["name"] == "rechercher_fiches" for c in self.tool_calls)

    def _loop(self, question: str | None = None) -> str:
        for _ in range(MAX_STEPS):
            msg = chat(self.messages, model=self.model, tools=tools.SCHEMAS)
            calls = msg.get("tool_calls") or []
            if not calls and question is not None and not self._searched():
                # le modèle veut répondre sans avoir consulté les fiches : on écarte ce brouillon,
                # on lance la recherche pour lui, puis il répond à partir des passages
                self._search_first(question)
                continue
            self.messages.append({"role": "assistant", "content": msg.get("content", ""),
                                  **({"tool_calls": calls} if calls else {})})
            if not calls:
                if msg.get("content", "").strip():
                    return msg["content"]
                self.messages.append({"role": "user", "content": "Réponds maintenant à ma question en français."})
                continue
            for call in calls:
                fn = call.get("function", {})
                name, args = fn.get("name", ""), fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                try:
                    result, text = self._run_tool(name, args)
                except Exception as e:  # erreur renvoyée au modèle pour qu'il corrige
                    result, text = f"erreur: {e}", f"Erreur de l'outil : {e}"
                self.tool_calls.append({"name": name, "args": args, "result": result})
                self.messages.append({"role": "tool", "content": text, "tool_name": name})
        return "Je n'ai pas pu terminer cette demande. Pouvez-vous la reformuler ?"

    def _output(self, text: str) -> dict:
        nums = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(self.hits)})
        cited = []
        for n in nums:
            if self.hits[n - 1]["doc_id"] not in cited:
                cited.append(self.hits[n - 1]["doc_id"])
        if nums:
            refs = "\n".join(f"[{n}] {self.hits[n-1]['source']} - {self.hits[n-1]['title']} : {self.hits[n-1]['url']}"
                             for n in nums)
            text = text.rstrip() + "\n\nSources :\n" + refs
        return {"answer": text, "citations": cited, "retrieved": self.retrieved[:5],
                "tool_calls": list(self.tool_calls), "pending_action": self.pending,
                "confirmation_demandee_avant_ecriture": self.pending is not None and self.writes == 0,
                "ecritures": self.writes}

    # ---- API ----
    def _search_first(self, question: str) -> None:
        """Recherche de secours : si le modèle s'apprête à répondre sans avoir appelé rechercher_fiches
        (0 appel sur 40 au premier essai avec qwen2.5:3b), on l'appelle pour lui, comme un tour d'outil.
        v2 la lançait avant tout le reste, mais le modèle n'appelait alors plus les autres outils."""
        args = {"question": question}
        result, text = self._run_tool("rechercher_fiches", args)
        self.tool_calls.append({"name": "rechercher_fiches", "args": args, "result": result})
        self.messages.append({"role": "assistant", "content": "",
                              "tool_calls": [{"function": {"name": "rechercher_fiches", "arguments": args}}]})
        self.messages.append({"role": "tool", "content": text, "tool_name": "rechercher_fiches"})

    def ask(self, question: str) -> dict:
        self.messages.append({"role": "user", "content": question})
        return self._output(self._loop(question))

    def confirmer(self, oui: bool) -> dict:
        """Réponse de l'utilisateur à la demande de confirmation."""
        if self.pending is None:
            return self.ask("oui" if oui else "non")
        if oui:
            entry = tools.noter_symptome(**{k: v for k, v in self.pending.items()
                                            if k in ("description", "date", "duree_minutes", "declencheur")})
            self.writes += 1
            self.tool_calls.append({"name": "noter_symptome", "args": self.pending, "result": "ecrit"})
            note = f"L'utilisateur a confirmé. Épisode enregistré : {json.dumps(entry, ensure_ascii=False)}"
        else:
            note = "L'utilisateur a refusé : rien n'a été enregistré."
        self.pending = None
        self.messages.append({"role": "user", "content": "oui" if oui else "non"})
        self.messages.append({"role": "tool", "content": note, "tool_name": "noter_symptome"})
        return self._output(self._loop())


def answer(question: str, agent_class=Agent) -> dict:
    """Un tour de conversation (pour eval.py). Si une confirmation est demandée,
    eval.py simule « oui » et vérifie qu'une seule écriture a lieu après."""
    agent = agent_class()
    out = agent.ask(question)
    if out["pending_action"] is not None:
        writes_before = out["ecritures"]
        after = agent.confirmer(True)
        out["confirmation_demandee_avant_ecriture"] = writes_before == 0
        out["ecritures_apres_confirmation"] = after["ecritures"]
        out["tool_calls"] = after["tool_calls"]
    return out


if __name__ == "__main__":
    import sys
    a = Agent()
    q = " ".join(sys.argv[1:]) or "Je suis un homme de 76 ans avec une FA, de l'hypertension et du diabète : quel est mon score CHA2DS2-VASc ?"
    out = a.ask(q)
    print(json.dumps(out["tool_calls"], ensure_ascii=False))
    print(out["answer"])
    while out["pending_action"] is not None:
        out = a.confirmer(input("Confirmer (oui/non) ? ").strip().lower().startswith("o"))
        print(out["answer"])
