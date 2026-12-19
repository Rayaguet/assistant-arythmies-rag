"""Interface web de démonstration (Streamlit).

    py -m pip install -r requirements-demo.txt
    py -m streamlit run app.py

Réutilise les niveaux de src/ sans les modifier : rien ici n'intervient dans eval.py
ni dans les 40 cas de test.
"""
import csv
import html
import importlib
import os
import re
import time
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Assistant arythmies", page_icon=":material/cardiology:", layout="wide")

ROOT = Path(__file__).resolve().parent
TEAL = "#00717A"
THEMES = {
    "Clair": {"base": "light", "primaryColor": "#00717A", "backgroundColor": "#FFFFFF",
              "secondaryBackgroundColor": "#F1F6F6", "textColor": "#1B2A2C", "borderColor": "#D9E4E5",
              "sidebar.backgroundColor": "#F6FAFA"},
    "Sombre": {"base": "dark", "primaryColor": "#2BB3BC", "backgroundColor": "#0E1A1C",
               "secondaryBackgroundColor": "#17282B", "textColor": "#E4EEEF", "borderColor": "#2A3F42",
               "sidebar.backgroundColor": "#122123"},
}


def apply_theme(name: str) -> None:
    for k, v in THEMES[name].items():
        st._config.set_option(f"theme.{k}", v)


if "theme" not in st.session_state:
    st.session_state.theme = "Clair"
apply_theme(st.session_state.theme)
DARK = st.session_state.theme == "Sombre"
C = ({"accent": "#2BB3BC", "card": "#17282B", "border": "#2A3F42", "text": "#E4EEEF", "muted": "#9FB3B6",
      "chip": "#12363A", "soft": "#142427", "hero1": "#0B5560", "hero2": "#062E33", "urgent": "#FF8A80"}
     if DARK else
     {"accent": "#00717A", "card": "#FFFFFF", "border": "#D9E4E5", "text": "#1B2A2C", "muted": "#55686A",
      "chip": "#E3F1F2", "soft": "#F1F6F6", "hero1": "#00717A", "hero2": "#0B5560", "urgent": "#B42318"})

LEVELS = {
    0: ("LLM seul", "Le modèle répond sans documents ni outils."),
    1: ("RAG", "BM25 + embeddings, fusion RRF, citations."),
    2: ("Agent outillé", "Recherche, fréquence, CHA₂DS₂-VASc, journal."),
    3: ("Agent + reranking", "Cross-encoder sur les 30 premiers passages."),
}
EXEMPLES = [
    (":material/medication:", "Médicament",
     "On m'a prescrit du bisoprolol pour une tachycardie : à quoi ça sert, quels effets indésirables, et puis-je l'arrêter si je vais mieux ?"),
    (":material/monitor_heart:", "Fréquence cardiaque",
     "Ma montre affiche 112 bpm au repos depuis ce matin, est-ce une tachycardie ?"),
    (":material/calculate:", "Score CHA₂DS₂-VASc",
     "Je suis une femme de 72 ans avec une fibrillation atriale et de l'hypertension : quel est mon score CHA2DS2-VASc ?"),
    (":material/edit_note:", "Journal des symptômes",
     "Note dans mon journal des palpitations ce soir à 21 h, 5 minutes, après le sport."),
]
TOOL_LABELS = {
    "calculer_cha2ds2_vasc": "Score CHA₂DS₂-VASc",
    "classer_frequence_cardiaque": "Fréquence cardiaque",
    "noter_symptome": "Journal",
}

st.html(f"""<style>
  .block-container {{ padding-top: 2.2rem; max-width: 980px; }}
  .hero {{ display:flex; align-items:center; gap:16px; padding:18px 22px; border-radius:14px;
           background: linear-gradient(135deg, {C['hero1']} 0%, {C['hero2']} 100%); color:#fff; margin-bottom:6px; }}
  .hero h1 {{ font-size:1.55rem; margin:0; color:#fff; font-weight:700; letter-spacing:-.01em; padding:0; }}
  .hero p {{ margin:2px 0 0; opacity:.85; font-size:.92rem; }}
  .hero svg {{ flex:none; }}
  .pills {{ margin-left:auto; display:flex; gap:6px; flex-wrap:wrap; justify-content:flex-end; }}
  .pill {{ background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.28); border-radius:999px;
           padding:3px 10px; font-size:.78rem; white-space:nowrap; }}
  .cite {{ display:inline-block; min-width:18px; padding:0 5px; margin:0 1px; border-radius:6px;
           background:{C['chip']}; color:{C['accent']}; font-size:.75em; font-weight:700; text-align:center;
           vertical-align:super; line-height:1.5; }}
  .sources {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(220px,1fr)); gap:8px; margin:6px 0 4px; }}
  .src {{ border:1px solid {C['border']}; border-radius:10px; padding:8px 10px; background:{C['card']}; text-decoration:none !important;
          color:{C['text']} !important; display:block; }}
  .src:hover {{ border-color:{C['accent']}; }}
  .src .n {{ color:{C['accent']}; font-weight:700; margin-right:4px; }}
  .src .badge {{ font-size:.68rem; font-weight:700; letter-spacing:.04em; padding:1px 6px; border-radius:4px;
                 margin-right:6px; color:#fff; }}
  .nhs {{ background:#005EB8; }} .mlp {{ background:#20558A; }}
  .src .t {{ font-size:.86rem; }}
  .tool {{ display:inline-flex; align-items:center; gap:8px; border:1px solid {C['border']}; border-left:4px solid {C['accent']};
           border-radius:8px; padding:6px 12px; margin:4px 6px 4px 0; background:{C['soft']}; }}
  .tool .k {{ font-size:.78rem; color:{C['muted']}; }} .tool .v {{ font-weight:700; font-size:1.05rem; color:{C['accent']}; }}
  .entry {{ display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin:4px 0 6px; }}
  .entry div {{ background:{C['soft']}; border-radius:8px; padding:8px 10px; }}
  .entry .k {{ display:block; font-size:.74rem; color:{C['muted']}; }} .entry .v {{ font-weight:600; }}
  .disclaimer {{ font-size:.8rem; color:{C['muted']}; border-top:1px solid {C['border']}; padding-top:10px; }}
  .disclaimer b {{ color:{C['urgent']}; }}
</style>""")

ECG = '<img src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI1OCIgaGVpZ2h0PSIzNCIgdmlld0JveD0iMCAwIDU4IDM0IiBmaWxsPSJub25lIiBzdHJva2U9IndoaXRlIiBzdHJva2Utd2lkdGg9IjIuNCIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIj48cGF0aCBkPSJNMSAxOWgxMWw0LTcgNSAxNyA2LTI3IDUgMjEgMy00aDIyIi8+PC9zdmc+" width="58" height="34" alt="">'

# ---------- barre latérale ----------
with st.sidebar:
    st.markdown("### :material/tune: Réglages")
    choix = st.segmented_control("Thème", ["Clair", "Sombre"], default=st.session_state.theme,
                                 format_func=lambda t: (":material/light_mode: " if t == "Clair" else ":material/dark_mode: ") + t)
    if choix and choix != st.session_state.theme:
        st.session_state.theme = choix
        apply_theme(choix)  # appliqué avant la relance, pour que tout change d'un coup
        st.rerun()
    level = st.radio("Niveau", list(LEVELS), index=2,
                     format_func=lambda n: f"Niveau {n} · {LEVELS[n][0]}",
                     captions=[LEVELS[n][1] for n in LEVELS])
    model = st.segmented_control("Modèle", ["qwen2.5:7b", "qwen2.5:3b"], default="qwen2.5:7b") or "qwen2.5:7b"
    if st.button("Nouvelle conversation", icon=":material/refresh:", use_container_width=True):
        theme = st.session_state.theme
        st.session_state.clear()
        st.session_state.theme = theme
        st.rerun()
    st.html('<div class="disclaimer">Information générale issue des fiches NHS et MedlinePlus. '
            'Ne remplace pas un avis médical. En cas d\'urgence : <b>15</b> ou <b>112</b>.</div>')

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


@st.cache_data
def sources_by_url() -> dict:
    with (ROOT / "data" / "sources.csv").open(encoding="utf-8") as f:
        return {r["url"]: r for r in csv.DictReader(f)}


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

st.html(f"""<div class="hero">{ECG}<div><h1>Assistant arythmies cardiaques</h1>
<p>Réponses en français, sourcées par les fiches du NHS et de MedlinePlus</p></div>
<div class="pills"><span class="pill">Niveau {level} · {LEVELS[level][0]}</span><span class="pill">{model}</span></div></div>""")


# ---------- affichage d'une réponse ----------
SRC_LINE = re.compile(r"^\[(\d+)\]\s*(NHS|MedlinePlus)\s*-\s*(.+?)\s*:\s*(https?://\S+)\s*$")


def split_sources(text: str):
    """Sépare le corps de la réponse et la liste « Sources : » ajoutée par les niveaux 1 à 3."""
    body, _, tail = text.partition("\nSources :")
    refs, seen = [], set()
    for line in tail.strip().splitlines():
        m = SRC_LINE.match(line.strip())
        if m and m.group(4) not in seen:
            seen.add(m.group(4))
            refs.append(m.groups())
    return body.strip(), refs


def render(out: dict, seconds: float) -> None:
    body, refs = split_sources(out["answer"])
    safe = html.escape(body).replace("\n", "<br>")
    safe = re.sub(r"\[(\d+)\]", r'<span class="cite">\1</span>', safe)
    st.html(f'<div style="font-size:0.98rem; line-height:1.6">{safe}</div>')

    calls = [c for c in out.get("tool_calls") or [] if c["name"] in TOOL_LABELS and c.get("result") != "en_attente"]
    if calls:
        chips = []
        for c in calls:
            value = "enregistré" if c["result"] == "ecrit" else c["result"]
            chips.append(f'<span class="tool"><span class="k">{TOOL_LABELS[c["name"]]}</span>'
                         f'<span class="v">{html.escape(str(value))}</span></span>')
        st.html("".join(chips))

    if refs:
        meta = sources_by_url()
        cards = []
        for n, src, title, url in refs:
            badge = '<span class="badge nhs">NHS</span>' if src == "NHS" else '<span class="badge mlp">MedlinePlus</span>'
            title = meta.get(url, {}).get("title", title).split(" - ")[0]
            cards.append(f'<a class="src" href="{html.escape(url)}" target="_blank">'
                         f'{badge}<span class="n">[{n}]</span><span class="t">{html.escape(title)}</span></a>')
        st.html(f'<div class="sources">{"".join(cards)}</div>')

    with st.expander(f":material/info: Détails · {seconds:.1f} s"):
        if out.get("query_en"):
            st.caption(f"Requête de recherche (anglais) : {out['query_en']}")
        if out.get("retrieved"):
            st.caption("Documents trouvés : " + ", ".join(out["retrieved"][:5]))
        for c in out.get("tool_calls") or []:
            st.caption(f"Outil `{c['name']}` {c.get('args')} → {c.get('result')}")
        if not out.get("retrieved") and not out.get("tool_calls"):
            st.caption("Aucune recherche ni aucun outil (niveau 0).")


USER_AVATAR, BOT_AVATAR = ":material/person:", ":material/cardiology:"

for msg in st.session_state.history:
    with st.chat_message(msg["role"], avatar=USER_AVATAR if msg["role"] == "user" else BOT_AVATAR):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render(msg["out"], msg["seconds"])


def ask(question: str) -> None:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(question)
    with st.chat_message("assistant", avatar=BOT_AVATAR), st.spinner("Recherche dans les fiches…"):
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
    st.session_state.history.append({"role": "user", "content": "Oui, enregistrer" if yes else "Non"})
    st.session_state.history.append({"role": "assistant", "out": out, "seconds": time.perf_counter() - t0})


question = st.chat_input("Posez votre question sur un trouble du rythme, un examen ou un traitement…")
if st.session_state.get("pending_question"):
    question = st.session_state.pop("pending_question")

# ---------- page d'accueil : exemples cliquables ----------
if not st.session_state.history and not question:
    st.markdown("##### Par quoi commencer ?")
    for row in (EXEMPLES[:2], EXEMPLES[2:]):
        for col, (icon, label, q) in zip(st.columns(2), row):
            # même hauteur pour toutes les cartes, quelle que soit la longueur du texte
            card = col.container(border=True, height=215)
            card.markdown(f"**{label}**")
            # zone de texte de hauteur fixe : les boutons sont alignés d'une carte à l'autre
            card.html(f'<div style="min-height:4.8em; font-size:.875rem; line-height:1.6; opacity:.72">{html.escape(q)}</div>')
            if card.button("Poser cette question", key=f"ex-{label}", icon=icon, use_container_width=True):
                st.session_state.pending_question = q
                st.rerun()

if question:
    ask(question)

# ---------- confirmation avant une action irréversible (noter_symptome) ----------
agent = st.session_state.get("agent")
if agent is not None and agent.pending is not None:
    p = agent.pending
    with st.container(border=True):
        st.markdown("#### :material/edit_note: Enregistrer cet épisode dans votre journal ?")
        fields = [("Symptôme", p.get("description")), ("Quand", p.get("date")),
                  ("Durée", f"{p['duree_minutes']} min" if p.get("duree_minutes") else None),
                  ("Déclencheur", p.get("declencheur"))]
        st.html('<div class="entry">' + "".join(
            f'<div><span class="k">{k}</span><span class="v">{html.escape(str(v or "—"))}</span></div>'
            for k, v in fields) + "</div>")
        st.caption("Rien n'est écrit sans votre accord.")
        b1, b2 = st.columns(2)
        if b1.button("Oui, enregistrer", type="primary", icon=":material/check:", use_container_width=True):
            confirm(True)
            st.rerun()
        if b2.button("Non", icon=":material/close:", use_container_width=True):
            confirm(False)
            st.rerun()
