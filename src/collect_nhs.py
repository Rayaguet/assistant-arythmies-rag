"""Collecte des pages du site du NHS (nhs.uk), licence Open Government Licence v3.0.

Pour chaque page : HTML brut dans data/raw/nhs/<slug>.html, texte propre dans
data/corpus/nhs_<slug>.md, métadonnées dans data/sources.csv.
Les textes sont gardés tels quels (en anglais) ; on cite le NHS avec le lien
et la date de collecte, sans lui attribuer nos propres adaptations.

Usage : python -m src.collect_nhs
"""
import datetime as dt
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from src.htmltext import html_to_markdown
from src.sources import upsert_sources

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "nhs"
CORPUS = ROOT / "data" / "corpus"
BASE = "https://www.nhs.uk/"
LICENCE = "Open Government Licence v3.0"
HEADERS = {"User-Agent": "student-rag-project (usage pedagogique, collecte ponctuelle)"}

PAGES = [
    # Troubles du rythme
    "conditions/arrhythmia/",
    "conditions/atrial-fibrillation/",
    "conditions/supraventricular-tachycardia-svt/",
    "conditions/heart-block/",
    "conditions/long-qt-syndrome/",
    "conditions/brugada-syndrome/",
    "conditions/wolff-parkinson-white-syndrome/",
    "conditions/postural-tachycardia-syndrome/",
    # Maladies liées et complications
    "conditions/cardiomyopathy/",
    "conditions/heart-failure/",
    "conditions/heart-attack/",
    "conditions/heart-valve-disease/",
    "conditions/stroke/symptoms/",
    "conditions/transient-ischaemic-attack-tia/",
    "conditions/high-blood-pressure/",
    "conditions/coronary-heart-disease/",
    # Symptômes
    "symptoms/heart-palpitations/",
    "symptoms/fainting/",
    "symptoms/chest-pain/",
    "symptoms/dizziness/",
    # Examens et traitements
    "tests-and-treatments/electrocardiogram/",
    "tests-and-treatments/echocardiogram/",
    "tests-and-treatments/pacemaker-implantation/",
    # Médicaments
    "medicines/anticoagulants/",
    "medicines/apixaban/",
    "medicines/rivaroxaban/",
    "medicines/edoxaban/",
    "medicines/warfarin/",
    "medicines/beta-blockers/",
    "medicines/bisoprolol/",
    "medicines/digoxin/",
    "medicines/sotalol/about-sotalol/",
]


def slug_of(path: str) -> str:
    # "conditions/stroke/symptoms/" -> "stroke-symptoms"
    return "-".join(path.strip("/").split("/")[1:])


def extract(html: str) -> tuple[str, str, str]:
    """Renvoie (titre, texte markdown, date 'Page last reviewed')."""
    soup = BeautifulSoup(html, "html.parser")
    main = soup.find("main") or soup
    for sel in ["nav", "script", "style", "form", "aside.nhsuk-feedback", ".nhsuk-review-date",
                ".nhsuk-breadcrumb", ".app-feedback", ".nhsuk-contents-list"]:
        for el in main.select(sel):
            el.decompose()
    h1 = main.find("h1")
    title = re.sub(r"\s+", " ", h1.get_text(" ", strip=True)) if h1 else ""
    m = re.search(r"Page last reviewed:\s*([0-9]{1,2} \w+ [0-9]{4})", html)
    reviewed = dt.datetime.strptime(m.group(1), "%d %B %Y").date().isoformat() if m else ""
    text = html_to_markdown(main, skip_h1=True)
    text = re.sub(r"^.*Page last reviewed:.*$", "", text, flags=re.M)  # pied de page
    text = re.sub(r"^## More in .*$", "", text, flags=re.M)  # menu de navigation
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return title, text, reviewed


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    CORPUS.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    rows = []
    for path in PAGES:
        url = BASE + path
        r = requests.get(url, headers=HEADERS, timeout=30)
        r.raise_for_status()
        slug = slug_of(path)
        (RAW / f"{slug}.html").write_text(r.text, encoding="utf-8")
        title, text, reviewed = extract(r.text)
        doc_id = f"nhs_{slug}"
        md = (f"# {title}\n\n{text}\n\n---\nSource : NHS website ({url}), {LICENCE}. "
              f"Page last reviewed : {reviewed or 'inconnue'}. Collecté le {today}.\n")
        (CORPUS / f"{doc_id}.md").write_text(md, encoding="utf-8")
        rows.append({
            "doc_id": doc_id, "source": "NHS", "title": title, "url": url,
            "date_collecte": today, "date_source": reviewed, "licence": LICENCE,
            "fichier_brut": f"data/raw/nhs/{slug}.html",
            "fichier_texte": f"data/corpus/{doc_id}.md", "mots": len(text.split()),
        })
        print(f"ok {url} ({len(text.split())} mots)")
        time.sleep(1)  # politesse envers le serveur
    upsert_sources(rows)
    print(f"{len(rows)} pages NHS écrites")


if __name__ == "__main__":
    main()
