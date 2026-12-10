"""Gestion de data/sources.csv : une ligne par document du corpus."""
import csv
from pathlib import Path

SOURCES = Path(__file__).resolve().parent.parent / "data" / "sources.csv"
FIELDS = ["doc_id", "source", "title", "url", "date_collecte", "date_source",
          "licence", "fichier_brut", "fichier_texte", "mots"]


def load_sources() -> list[dict]:
    if not SOURCES.exists():
        return []
    with SOURCES.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def upsert_sources(rows: list[dict]) -> None:
    """Ajoute ou remplace les lignes (clé : doc_id), triées par doc_id."""
    by_id = {r["doc_id"]: r for r in load_sources()}
    for r in rows:
        by_id[r["doc_id"]] = r
    with SOURCES.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for k in sorted(by_id):
            w.writerow(by_id[k])
