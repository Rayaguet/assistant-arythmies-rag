"""Fidélité des réponses (niveaux 1 à 3) : juge LLM sur les réponses déjà enregistrées.

Pour chaque cas d'un fichier runs/*.json, on donne au juge les passages réellement
fournis au modèle et sa réponse, et on lui demande si chaque affirmation est
soutenue par les passages. Score : 1 (tout est soutenu), 0,5 (en partie), 0 (non).
Les cas d'abstention sans affirmation ne sont pas jugés.

    py -m src.faithfulness --level 2 --model qwen2.5:7b@v3 [--judge qwen2.5:7b]

Écrit le score par cas dans le fichier runs (clé "fidelite") et un résumé dans fidelite.csv.
Limite : un juge de la même famille que le modèle évalué peut être indulgent ; on le signale.
"""
import argparse
import csv
import datetime as dt
import json
import re
import statistics
from pathlib import Path

from src.chunking import load_chunks
from src.llm import chat

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "fidelite.csv"

JUDGE_PROMPT = """Tu es un évaluateur strict. On te donne des PASSAGES (en anglais) et une RÉPONSE (en français)
écrite à partir de ces passages. Vérifie chaque affirmation factuelle de la réponse.
- SOUTENUE : toutes les affirmations médicales de la réponse se retrouvent dans les passages.
- PARTIELLE : certaines affirmations ne sont pas dans les passages.
- NON : l'essentiel de la réponse n'est pas dans les passages, ou elle les contredit.
Les phrases de prudence (consulter un médecin, appeler le 15) et les résultats de calcul d'outils ne comptent pas.
Réponds par un seul mot : SOUTENUE, PARTIELLE ou NON."""

SCORES = {"SOUTENUE": 1.0, "PARTIELLE": 0.5, "NON": 0.0}


def passages_of(detail: dict) -> list[str]:
    ids = list(detail.get("passages") or [])
    for c in detail.get("tool_calls") or []:
        if c.get("name") == "rechercher_fiches" and isinstance(c.get("result"), list):
            ids += c["result"]
    return list(dict.fromkeys(ids))


def judge(answer: str, texts: list[str], model: str) -> float | None:
    answer = answer.split("\n\nSources :")[0]
    if not texts or "ne trouve pas cette information" in answer.lower():
        return None
    prompt = "PASSAGES :\n\n" + "\n\n".join(texts) + f"\n\nRÉPONSE :\n{answer}\n\nVerdict :"
    out = chat([{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": prompt}], model=model)
    m = re.search(r"SOUTENUE|PARTIELLE|NON", out.get("content", "").upper())
    return SCORES[m.group(0)] if m else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--level", type=int, required=True)
    p.add_argument("--model", required=True, help="modèle évalué avec son étiquette, ex. qwen2.5:7b@v3")
    p.add_argument("--judge", default="qwen2.5:7b")
    args = p.parse_args()
    chunks = {c["chunk_id"]: c for c in load_chunks()}
    tag = args.model.replace(":", "-").replace("@", "-")
    files = sorted(RUNS.glob(f"level{args.level}_{tag}_run*_*.json"))
    rows = []
    for f in files:
        detail = json.loads(f.read_text(encoding="utf-8"))
        for d in detail:
            texts = [f"[{chunks[i]['title']}] {chunks[i]['text']}" for i in passages_of(d) if i in chunks]
            d["fidelite"] = judge(d.get("answer", ""), texts, args.judge)
            print(f"{f.stem} {d['id']} fidelite={d['fidelite']}", flush=True)
        f.write_text(json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
        vals = [d["fidelite"] for d in detail if d["fidelite"] is not None]
        rows.append({"date": dt.date.today().isoformat(), "fichier": f.name, "niveau": args.level,
                     "modele": args.model, "juge": args.judge, "n_juges": len(vals),
                     "fidelite_moy": round(statistics.mean(vals), 3) if vals else ""})
    new = not OUT.exists()
    with OUT.open("a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} lignes ajoutées à {OUT.name}")


if __name__ == "__main__":
    main()
