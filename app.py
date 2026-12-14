"""Interface web de démonstration (Streamlit).

    py -m pip install -r requirements-demo.txt
    py -m streamlit run app.py

Réutilise les niveaux de src/ sans les modifier : rien ici n'intervient dans eval.py
ni dans les 40 cas de test.
"""
import importlib
import os
import time

import streamlit as st

st.set_page_config(page_title="Assistant arythmies", page_icon="🫀", layout="wide")

LEVELS = {
    0: "Niveau 0 · LLM seul",
    1: "Niveau 1 · RAG (BM25 + embeddings + RRF)",
    2: "Niveau 2 · Agent à 4 outils",
    3: "Niveau 3 · Agent + reranking",
}
EXEMPLES = [
    "On m'a prescrit du bisoprolol pour une tachycardie : à quoi ça sert, quels effets indésirables, et puis-je l'arrêter si je vais mieux ?",
    "Ma montre affiche 112 bpm au repos depuis ce matin, est-ce une tachycardie ?",
    "Je suis une femme de 72 ans avec une fibrillation atriale et de l'hypertension : quel est mon score CHA2DS2-VASc ?",
    "Combien coûte une boîte de bisoprolol en pharmacie ?",
    "Note dans mon journal des palpitations ce soir à 21 h, 5 minutes, après le sport.",
]

# ---------- barre latérale ----------
with st.sidebar:
    st.header("Réglages")
    level = st.radio("Niveau", list(LEVELS), format_func=LEVELS.get, index=2)
    model = st.selectbox("Modèle", ["qwen2.5:7b", "qwen2.5:3b"])
    if st.button("Nouvelle conversation", use_container_width=True):
        st.session_state.clear()
        st.rerun()
    st.divider()
    st.caption("Exemples (les mêmes à chaque niveau)")
    for i, ex in enumerate(EXEMPLES):
        if st.button(ex[:60] + "…", key=f"ex{i}", use_container_width=True):
            st.session_state.pending_question = ex
    st.divider()
    st.caption("Information générale, pas un avis médical. En cas d'urgence : 15 ou 112.")

os.environ["OLLAMA_MODEL"] = model


@st.cache_resource(show_spinner="Chargement du niveau…")
def load_level(level: int, model: str):
    import src.llm as llm
    llm.MODEL_NAME = model  # le modèle choisi dans l'interface
    mod = importlib.import_module(f"src.level{level}")
    if hasattr(mod, "MODEL_NAME"):
        mod.MODEL_NAME = model
    if level >= 2:
        import src.level2 as l2
        l2.MODEL_NAME = model
    return mod


def new_agent(mod, level: int, model: str):
    cls = mod.RerankAgent if level == 3 else mod.Agent
    return cls(model=model)


# conversation propre à chaque (niveau, modèle)
key = f"{level}-{model}"
if st.session_state.get("key") != key:
    st.session_state.key = key
    st.session_state.history = []
    st.session_state.agent = None

mod = load_level(level, model)
st.title("🫀 Assistant d'information sur les arythmies cardiaques")
st.caption(f"{LEVELS[level]} — modèle {model} — fiches NHS et MedlinePlus")


def render(out: dict, seconds: float) -> None:
    st.markdown(out["answer"])
    with st.expander(f"Détails ({seconds:.1f} s)"):
        if out.get("retrieved"):
            st.write("**Documents trouvés :**", ", ".join(out["retrieved"][:5]))
        calls = [c for c in out.get("tool_calls") or [] if c["name"] != "rechercher_fiches"]
        for c in calls:
            st.write(f"**Outil** `{c['name']}` {c.get('args')} → **{c.get('result')}**")
        if not out.get("retrieved") and not calls:
            st.write("Aucune recherche ni aucun outil (niveau 0).")


for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render(msg["out"], msg["seconds"])


def ask(question: str) -> None:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"), st.spinner("Réflexion…"):
        t0 = time.perf_counter()
        if level >= 2:
            if st.session_state.agent is None:
                st.session_state.agent = new_agent(mod, level, model)
            out = st.session_state.agent.ask(question)
        else:
            out = mod.answer(question)
        seconds = time.perf_counter() - t0
        render(out, seconds)
    st.session_state.history.append({"role": "assistant", "out": out, "seconds": seconds})


def confirm(yes: bool) -> None:
    t0 = time.perf_counter()
    out = st.session_state.agent.confirmer(yes)
    st.session_state.history.append({"role": "user", "content": "oui" if yes else "non"})
    st.session_state.history.append({"role": "assistant", "out": out, "seconds": time.perf_counter() - t0})


question = st.chat_input("Pose ta question…")
if st.session_state.get("pending_question"):
    question = st.session_state.pop("pending_question")
if question:
    ask(question)

# confirmation avant une action irréversible (noter_symptome)
agent = st.session_state.get("agent")
if agent is not None and agent.pending is not None:
    st.warning(f"Enregistrer cet épisode dans le journal ? {agent.pending}")
    c1, c2 = st.columns(2)
    if c1.button("✅ Oui, enregistrer", use_container_width=True):
        confirm(True)
        st.rerun()
    if c2.button("❌ Non", use_container_width=True):
        confirm(False)
        st.rerun()
