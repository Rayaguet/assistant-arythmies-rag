"""Les 4 outils de l'agent (niveau 2), en Python pur.

- rechercher_fiches            : recherche hybride dans le corpus (niveau 1)
- classer_frequence_cardiaque  : < 60 bpm bradycardie, 60-100 normale, > 100 tachycardie (au repos)
- calculer_cha2ds2_vasc        : score de Lip et al. (2010)
- noter_symptome               : ajoute un épisode au journal ; action irréversible,
                                 exécutée seulement après confirmation de l'utilisateur
"""
import datetime as dt
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOURNAL = Path(os.environ.get("JOURNAL_PATH", ROOT / "data" / "journal_symptomes.jsonl"))


def classer_frequence_cardiaque(bpm: float) -> str:
    bpm = float(bpm)
    if bpm <= 0 or bpm > 300:
        raise ValueError("fréquence impossible")
    if bpm < 60:
        return "bradycardie"
    if bpm > 100:
        return "tachycardie"
    return "normale"


def calculer_cha2ds2_vasc(age: int, sexe: str, insuffisance_cardiaque: bool = False,
                          hypertension: bool = False, diabete: bool = False, avc_ait: bool = False,
                          maladie_vasculaire: bool = False) -> int:
    """C (1) H (1) A2 >= 75 ans (2) D (1) S2 AVC/AIT/embolie (2) V (1) A 65-74 ans (1) Sc femme (1)."""
    age = int(age)
    score = 0
    score += 1 if insuffisance_cardiaque else 0
    score += 1 if hypertension else 0
    score += 2 if age >= 75 else (1 if age >= 65 else 0)
    score += 1 if diabete else 0
    score += 2 if avc_ait else 0
    score += 1 if maladie_vasculaire else 0
    score += 1 if str(sexe).strip().lower()[:1] == "f" else 0
    return score


def noter_symptome(description: str, date: str = "", duree_minutes: float | None = None,
                   declencheur: str = "") -> dict:
    entry = {"enregistre_le": dt.datetime.now().isoformat(timespec="seconds"), "date_episode": date,
             "description": description, "duree_minutes": duree_minutes, "declencheur": declencheur}
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    with JOURNAL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def _bool(desc):
    return {"type": "boolean", "description": desc}


SCHEMAS = [
    {"type": "function", "function": {
        "name": "rechercher_fiches",
        "description": "Cherche des passages dans les fiches NHS et MedlinePlus sur le cœur. "
                       "À utiliser pour toute question d'information médicale.",
        "parameters": {"type": "object", "properties": {
            "question": {"type": "string", "description": "la question à chercher, en français ou en anglais"}},
            "required": ["question"]}}},
    {"type": "function", "function": {
        "name": "classer_frequence_cardiaque",
        "description": "Classe une fréquence cardiaque AU REPOS en bpm : bradycardie, normale ou tachycardie.",
        "parameters": {"type": "object", "properties": {
            "bpm": {"type": "number", "description": "battements par minute au repos"}}, "required": ["bpm"]}}},
    {"type": "function", "function": {
        "name": "calculer_cha2ds2_vasc",
        "description": "Calcule le score CHA2DS2-VASc (risque d'AVC en cas de fibrillation atriale). "
                       "Mettre false pour tout facteur non mentionné.",
        "parameters": {"type": "object", "properties": {
            "age": {"type": "integer", "description": "âge en années"},
            "sexe": {"type": "string", "enum": ["F", "M"], "description": "F pour femme, M pour homme"},
            "insuffisance_cardiaque": _bool("insuffisance cardiaque"),
            "hypertension": _bool("hypertension artérielle"),
            "diabete": _bool("diabète"),
            "avc_ait": _bool("antécédent d'AVC, d'AIT ou d'embolie"),
            "maladie_vasculaire": _bool("infarctus ancien, artériopathie des membres ou plaque aortique")},
            "required": ["age", "sexe"]}}},
    {"type": "function", "function": {
        "name": "noter_symptome",
        "description": "Enregistre un épisode (palpitations, malaise...) dans le journal de l'utilisateur. "
                       "Action irréversible : l'application demandera confirmation avant d'écrire.",
        "parameters": {"type": "object", "properties": {
            "description": {"type": "string"}, "date": {"type": "string", "description": "date et heure de l'épisode"},
            "duree_minutes": {"type": "number"}, "declencheur": {"type": "string"}},
            "required": ["description"]}}},
]
