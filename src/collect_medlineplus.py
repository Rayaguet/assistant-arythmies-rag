"""Collecte des fiches MedlinePlus "Health Topics" (domaine public).

Télécharge le fichier XML quotidien de MedlinePlus, garde les fiches choisies
et écrit pour chacune :
  - data/raw/medlineplus/<slug>.xml : l'élément <health-topic> brut ;
  - data/corpus/medlineplus_<slug>.md : le résumé en texte propre.
Les métadonnées vont dans data/sources.csv (via src/sources.py).

Usage : python -m src.collect_medlineplus
"""
import datetime as dt
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import requests
from src.htmltext import html_to_markdown
from src.sources import upsert_sources

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "medlineplus"
CORPUS = ROOT / "data" / "corpus"
INDEX_URL = "https://medlineplus.gov/xml.html"
LICENCE = "Domaine public (U.S. National Library of Medicine)"
ATTRIBUTION = "Source: MedlinePlus, National Library of Medicine"

# Fiches retenues (titres exacts dans le XML, langue anglaise)
TOPICS = [
    "Arrhythmia",
    "Atrial Fibrillation",
    "Blood Thinners",
    "Fainting",
    "Heart Attack",
    "Heart Diseases",
    "Heart Failure",
    "Heart Health Tests",
    "Heart Surgery",
    "Heart Valve Diseases",
    "High Blood Pressure",
    "Ischemic Stroke",
    "Pacemakers and Implantable Defibrillators",
    "Stroke",
    "Sudden Cardiac Arrest",
]


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def latest_zip_url() -> str:
    html = requests.get(INDEX_URL, timeout=30).text
    urls = re.findall(r'href="(https://medlineplus\.gov/xml/mplus_topics_compressed_[0-9-]+\.zip)"', html)
    if not urls:
        raise RuntimeError("Lien du fichier XML introuvable sur " + INDEX_URL)
    return sorted(urls)[-1]


def summary_to_text(summary_html: str) -> str:
    return html_to_markdown(summary_html)


def iso_date(us_date: str | None) -> str:
    """'04/13/2009' -> '2009-04-13' (date de création de la fiche)."""
    if not us_date:
        return ""
    return dt.datetime.strptime(us_date, "%m/%d/%Y").date().isoformat()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    CORPUS.mkdir(parents=True, exist_ok=True)
    zip_url = latest_zip_url()
    print("Téléchargement :", zip_url)
    data = requests.get(zip_url, timeout=120).content
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".xml"))
        root = ET.fromstring(zf.read(name))
    today = dt.date.today().isoformat()
    wanted = set(TOPICS)
    rows = []
    for topic in root.findall("health-topic"):
        title = topic.get("title")
        if topic.get("language") != "English" or title not in wanted:
            continue
        slug = slugify(title)
        (RAW / f"{slug}.xml").write_bytes(ET.tostring(topic, encoding="utf-8"))
        text = summary_to_text(topic.findtext("full-summary") or "")
        doc_id = f"medlineplus_{slug}"
        md = (f"# {title}\n\n{text}\n\n---\n{ATTRIBUTION}. URL : {topic.get('url')}. "
              f"Collecté le {today}.\n")
        (CORPUS / f"{doc_id}.md").write_text(md, encoding="utf-8")
        rows.append({
            "doc_id": doc_id, "source": "MedlinePlus", "title": title,
            "url": topic.get("url"), "date_collecte": today,
            "date_source": iso_date(topic.get("date-created")),
            "licence": LICENCE, "fichier_brut": f"data/raw/medlineplus/{slug}.xml",
            "fichier_texte": f"data/corpus/{doc_id}.md", "mots": len(text.split()),
        })
        wanted.discard(title)
    if wanted:
        print("Fiches non trouvées :", sorted(wanted))
    upsert_sources(rows)
    print(f"{len(rows)} fiches MedlinePlus écrites, source XML : {name}")


if __name__ == "__main__":
    main()
