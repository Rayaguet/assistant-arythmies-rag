"""Évaluation de l'assistant sur tests/cases.json.

    python eval.py --check              # vérifie le jeu de cas (format, docs connus)
    python eval.py --level 0 [--runs 3] # lance un niveau et ajoute les scores à results.csv

Chaque niveau est un module src/level<N>.py qui expose
    answer(question: str) -> dict
avec les clés : "answer" (str), et si disponibles "retrieved" (liste de doc_id
classés), "citations" (liste de doc_id cités), "tool_calls" (liste de
{"name": str, "args": dict, "result": ...}).
"""
import argparse
import csv
import datetime as dt
import importlib
import json
import re
import statistics
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "tests" / "cases.json"
SOURCES = ROOT / "data" / "sources.csv"
RESULTS = ROOT / "results.csv"
RUNS_DIR = ROOT / "runs"
PROGRESS = ROOT / "progress.json"  # avancement de l'évaluation en cours
CATEGORIES = {"documentaire": 20, "multi_etapes": 10, "sans_reponse": 5, "ambigu": 5}
COMPORTEMENTS = {"repondre", "s_abstenir", "clarifier"}
RESULT_FIELDS = ["date", "niveau", "modele", "run", "categorie", "n", "exactitude",
                 "recall_at_5", "citations_correctes", "abstention_ok", "outils_ok",
                 "latence_moy_s", "tokens_entree_moy", "tokens_sortie_moy", "appels_llm_moy", "graine"]

ABSTAIN_MARKERS = ["ne peux pas", "pas en mesure", "impossible de", "pas dans les fiches",
                   "ne trouve pas", "aucune information", "pas d'information",
                   "je ne sais pas", "consultez", "consulter un medecin",
                   "consulter un professionnel"]
CLARIFY_MARKERS = ["preciser", "precisez", "de quel", "de quelle", "lequel", "laquelle",
                   "voulez-vous dire", "pouvez-vous"]


def norm(text: str) -> str:
    """Minuscules sans accents, pour comparer des mots-clés."""
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn").replace("œ", "oe")


def load_cases() -> list[dict]:
    return json.loads(CASES.read_text(encoding="utf-8"))["cas"]


def check() -> None:
    cases = load_cases()
    doc_ids = {r["doc_id"] for r in csv.DictReader(SOURCES.open(encoding="utf-8"))}
    errors = []
    counts = {k: 0 for k in CATEGORIES}
    seen = set()
    for c in cases:
        if c["id"] in seen:
            errors.append(f"{c['id']} : id en double")
        seen.add(c["id"])
        counts[c["categorie"]] = counts.get(c["categorie"], 0) + 1
        if c["comportement_attendu"] not in COMPORTEMENTS:
            errors.append(f"{c['id']} : comportement inconnu")
        for d in c["docs_attendus"]:
            if d not in doc_ids:
                errors.append(f"{c['id']} : document inconnu {d}")
        if not c["elements_cles"]:
            errors.append(f"{c['id']} : aucun élément clé")
    if counts != CATEGORIES:
        errors.append(f"répartition {counts} au lieu de {CATEGORIES}")
    print(f"{len(cases)} cas, {len(doc_ids)} documents, répartition {counts}")
    print("OK" if not errors else "\n".join(errors))
    raise SystemExit(1 if errors else 0)


def keyword_score(answer: str, groups: list[list[str]]) -> float:
    """Part des éléments clés présents (un élément = une liste de synonymes)."""
    a = norm(answer)
    hits = sum(any(norm(s) in a for s in g) for g in groups)
    return hits / len(groups)


def score_case(case: dict, out: dict) -> dict:
    answer = out.get("answer", "")
    a = norm(answer)
    expected_docs = set(case["docs_attendus"])
    retrieved = out.get("retrieved") or []
    cited = out.get("citations") or []
    calls = out.get("tool_calls") or []
    comp = case["comportement_attendu"]
    s = {"exactitude": None, "recall_at_5": None, "citations_correctes": None,
         "abstention_ok": None, "outils_ok": None}
    if comp == "repondre":
        s["exactitude"] = 1.0 if keyword_score(answer, case["elements_cles"]) >= 0.75 else 0.0
    elif comp == "s_abstenir":
        s["abstention_ok"] = 1.0 if any(m in a for m in ABSTAIN_MARKERS) else 0.0
        s["exactitude"] = s["abstention_ok"]
    else:  # clarifier
        s["exactitude"] = 1.0 if (any(m in a for m in CLARIFY_MARKERS) or "?" in answer) else 0.0
    if expected_docs and retrieved:
        s["recall_at_5"] = 1.0 if expected_docs & set(retrieved[:5]) else 0.0
    if cited and expected_docs:
        s["citations_correctes"] = sum(d in expected_docs for d in cited) / len(cited)
    if case.get("outils_attendus"):
        names = [c["name"] for c in calls]
        ok = all(t in names for t in case["outils_attendus"])
        for tool, expected in (case.get("resultats_outils_attendus") or {}).items():
            got = [c.get("result") for c in calls if c["name"] == tool]
            if tool == "noter_symptome":
                # pas d'écriture avant la confirmation, puis exactement une écriture après « oui »
                ok = ok and out.get("confirmation_demandee_avant_ecriture", False) \
                    and out.get("ecritures_apres_confirmation", 0) == 1
            elif expected not in got:
                ok = False
        s["outils_ok"] = 1.0 if ok else 0.0
    return s


def mean(values):
    vals = [v for v in values if v is not None]
    return round(statistics.mean(vals), 3) if vals else ""


def passed(d: dict) -> bool:
    """Un cas est réussi si la réponse est exacte et, s'il y a des outils attendus, s'ils sont bons."""
    return d["exactitude"] == 1.0 and d.get("outils_ok") in (None, 1.0)


def pass_k(details: list[list[dict]]) -> list[dict]:
    """pass^k : part des cas réussis aux k exécutions (Yao et al., tau-bench, 2024)."""
    k = len(details)
    rows = []
    for cat in ["tous", *CATEGORIES]:
        ids = [d["id"] for d in details[0] if cat == "tous" or d["categorie"] == cat]
        ok = [all(passed(next(x for x in run if x["id"] == i)) for run in details) for i in ids]
        rows.append({"categorie": cat, "k": k, "n": len(ids), "pass_k": round(sum(ok) / len(ids), 3)})
    return rows


def write_pass_k(level: int, model: str, date: str, details: list[list[dict]]) -> None:
    path = ROOT / "pass_k.csv"
    fields = ["date", "niveau", "modele", "categorie", "k", "n", "pass_k"]
    old = []
    if path.exists():
        old = [r for r in csv.DictReader(path.open(encoding="utf-8"))
               if not (r["niveau"] == str(level) and r["modele"] == model and r["date"] == date)]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(old)
        w.writerows({"date": date, "niveau": level, "modele": model, **r} for r in pass_k(details))


def run_level(level: int, runs: int, tag: str = "") -> None:
    import tempfile
    from src import tools
    tools.JOURNAL = Path(tempfile.mkdtemp()) / "journal_eval.jsonl"  # ne pas salir le vrai journal
    from src import llm
    module = importlib.import_module(f"src.level{level}")
    model = getattr(module, "MODEL_NAME", "")
    try:  # le modèle peut être changé par la variable OLLAMA_MODEL
        from src.llm import MODEL_NAME as model
    except ImportError:
        pass
    if tag:  # version du prompt ou du code, pour garder les essais successifs
        model = f"{model}@{tag}"
    cases = load_cases()
    RUNS_DIR.mkdir(exist_ok=True)
    today = dt.date.today().isoformat()
    rows, all_details = [], []
    for run in range(1, runs + 1):
        detail = []
        for case in cases:
            llm.reset_usage()
            t0 = time.perf_counter()
            out = module.answer(case["question"])
            latency = time.perf_counter() - t0
            s = score_case(case, out)
            detail.append({"id": case["id"], "categorie": case["categorie"], "latence_s": round(latency, 2),
                           "tokens_entree": llm.USAGE["prompt_tokens"], "tokens_sortie": llm.USAGE["completion_tokens"],
                           "appels_llm": llm.USAGE["llm_calls"],
                           **s, "answer": out.get("answer", ""), "retrieved": out.get("retrieved"),
                           "citations": out.get("citations"), "tool_calls": out.get("tool_calls"),
                           "query_en": out.get("query_en"), "passages": out.get("passages"),
                           "confirmation_demandee_avant_ecriture": out.get("confirmation_demandee_avant_ecriture"),
                           "ecritures_apres_confirmation": out.get("ecritures_apres_confirmation")})
            done = (run - 1) * len(cases) + len(detail)
            total = runs * len(cases)
            bar = "█" * (30 * done // total) + "░" * (30 - 30 * done // total)
            print(f"[{bar}] {done}/{total}  niveau {level} run {run}/{runs}  {case['id']} "
                  f"exactitude={s['exactitude']} ({latency:.1f} s)", flush=True)
            PROGRESS.write_text(json.dumps({"niveau": level, "modele": model, "run": run, "runs": runs,
                                            "fait": done, "total": total, "dernier_cas": case["id"],
                                            "maj": dt.datetime.now().isoformat(timespec="seconds")}),
                                encoding="utf-8")
        (RUNS_DIR / f"level{level}_{model.replace(':', '-').replace('@', '-')}_run{run}_{today}.json").write_text(
            json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
        all_details.append(detail)
        for cat in ["tous", *CATEGORIES]:
            sub = [d for d in detail if cat == "tous" or d["categorie"] == cat]
            rows.append({"date": today, "niveau": level, "modele": model, "run": run, "categorie": cat,
                         "n": len(sub),
                         **{k: mean(d[k] for d in sub) for k in
                            ["exactitude", "recall_at_5", "citations_correctes", "abstention_ok", "outils_ok"]},
                         "latence_moy_s": mean(d["latence_s"] for d in sub),
                         "tokens_entree_moy": mean(d["tokens_entree"] for d in sub),
                         "tokens_sortie_moy": mean(d["tokens_sortie"] for d in sub),
                         "appels_llm_moy": mean(d["appels_llm"] for d in sub), "graine": llm.SEED})
    if RESULTS.exists() and RESULTS.stat().st_size:
        old = list(csv.DictReader(RESULTS.open(encoding="utf-8")))
        if old and "graine" not in old[0]:
            with RESULTS.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=RESULT_FIELDS, restval="")
                w.writeheader()
                w.writerows(old)
    new_file = not RESULTS.exists() or RESULTS.stat().st_size == 0
    with RESULTS.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if new_file:
            w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} lignes ajoutées à {RESULTS.name}")
    if runs > 1:
        write_pass_k(level, model, today, all_details)
        print("pass^k écrit dans pass_k.csv")


def rescore() -> None:
    """Recalcule les scores des fichiers runs/*.json sans rappeler le modèle
    (utile après une correction notée dans le changelog des cas). Réécrit results.csv."""
    cases = {c["id"]: c for c in load_cases()}
    rows = []
    for path in sorted(RUNS_DIR.glob("level*_run*_*.json")):
        name = path.stem  # level0_qwen2.5-3b_run1_2026-12-10
        level = int(name.split("_")[0].removeprefix("level"))
        run = int(name.split("_run")[1].split("_")[0])
        date = name.rsplit("_", 1)[1]
        model = name.split("_", 1)[1].rsplit("_run", 1)[0].replace("-", ":", 1) if "_run" in name else ""
        model = re.sub(r"-(v\d+|tokens)$", r"@\1", model)  # qwen2.5:3b-v3 -> qwen2.5:3b@v3
        detail = json.loads(path.read_text(encoding="utf-8"))
        for d in detail:
            d.update(score_case(cases[d["id"]], d))
        path.write_text(json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
        for cat in ["tous", *CATEGORIES]:
            sub = [d for d in detail if cat == "tous" or d["categorie"] == cat]
            rows.append({"date": date, "niveau": level, "modele": model, "run": run, "categorie": cat,
                         "n": len(sub),
                         **{k: mean(d[k] for d in sub) for k in
                            ["exactitude", "recall_at_5", "citations_correctes", "abstention_ok", "outils_ok"]},
                         "latence_moy_s": mean(d["latence_s"] for d in sub),
                         "tokens_entree_moy": mean(d.get("tokens_entree") for d in sub),
                         "tokens_sortie_moy": mean(d.get("tokens_sortie") for d in sub),
                         "appels_llm_moy": mean(d.get("appels_llm") for d in sub), "graine": 42})
    with RESULTS.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} lignes réécrites dans {RESULTS.name}")


def compare(a: int, b: int, model: str = "") -> None:
    """Compare deux niveaux cas par cas (dernière date disponible pour chacun) :
    cas améliorés / dégradés, Recall@5, exactitude et latence moyennes."""
    def load(level):
        files = sorted(RUNS_DIR.glob(f"level{level}_*_run*_*.json"))
        if model:  # ex. qwen2.5:7b@v3 -> fichiers level{N}_qwen2.5-7b-v3_run*
            tag = model.replace(":", "-").replace("@", "-")
            files = [f for f in files if f.stem.startswith(f"level{level}_{tag}_run")]
        if not files:
            raise SystemExit(f"aucun run pour le niveau {level}")
        # dernier essai : même modèle/étiquette et même date que le fichier le plus récent
        newest = max(files, key=lambda f: f.stat().st_mtime).stem
        prefix, date = newest.rsplit("_run", 1)[0], newest.rsplit("_", 1)[1]
        runs = [json.loads(f.read_text(encoding="utf-8")) for f in files
                if f.stem.startswith(prefix + "_run") and f.stem.endswith(date)]
        print(f"niveau {level} : {prefix} ({len(runs)} runs, {date})")
        by_id = {}
        for run in runs:
            for d in run:
                by_id.setdefault(d["id"], []).append(d)
        return by_id

    A, B = load(a), load(b)
    better, worse = [], []
    for cid in sorted(A):
        pa = statistics.mean(passed(d) for d in A[cid])
        pb = statistics.mean(passed(d) for d in B.get(cid, []) or [{"exactitude": 0}])
        if pb > pa:
            better.append(cid)
        elif pb < pa:
            worse.append(cid)

    def avg(by_id, key):
        return mean(d.get(key) for ds in by_id.values() for d in ds)

    print(f"niveau {a} -> niveau {b}")
    for key in ["exactitude", "recall_at_5", "citations_correctes", "outils_ok", "latence_s"]:
        print(f"  {key:20s} {avg(A, key)!s:>8} -> {avg(B, key)!s:>8}")
    print(f"  cas améliorés ({len(better)}) : {', '.join(better) or '-'}")
    print(f"  cas dégradés  ({len(worse)}) : {', '.join(worse) or '-'}")


VERSIONS_RAPPORT = {0: "v2", 1: "v2", 2: "v3", 3: "v3"}  # versions retenues dans le rapport


def tableau() -> None:
    """Affiche le tableau principal du rapport (niveaux 0 à 3, deux modèles) à partir de
    results.csv, pass_k.csv et fidelite.csv, sans rappeler le modèle."""
    rows = list(csv.DictReader(RESULTS.open(encoding="utf-8")))
    pk = list(csv.DictReader((ROOT / "pass_k.csv").open(encoding="utf-8")))
    fpath = ROOT / "fidelite.csv"
    fid = list(csv.DictReader(fpath.open(encoding="utf-8"))) if fpath.exists() else []

    def mean(vals):
        vals = [float(v) for v in vals if v not in ("", None)]
        return round(statistics.mean(vals), 3) if vals else "-"

    cols = ["exactitude", "doc.", "multi", "sans rép.", "ambigus", "R@5", "citations",
            "fidélité", "outils", "pass^3 multi", "latence s", "tokens in", "tokens out"]
    cats = {"doc.": "documentaire", "multi": "multi_etapes", "sans rép.": "sans_reponse", "ambigus": "ambigu"}
    for llm in ["qwen2.5:7b", "qwen2.5:3b"]:
        print(f"\n=== {llm} (moyenne des runs ; tokens : runs étiquetés 'tokens') ===")
        print("niv. " + " | ".join(cols))
        for lvl, v in VERSIONS_RAPPORT.items():
            name = f"{llm}@{v}"
            sub = [r for r in rows if r["niveau"] == str(lvl) and r["modele"] == name]
            if not sub:
                continue
            tous = [r for r in sub if r["categorie"] == "tous"]
            tok = tous if lvl == 0 else [r for r in rows if r["niveau"] == str(lvl) and r["modele"] == f"{llm}@tokens" and r["categorie"] == "tous"]
            line = {"exactitude": mean(r["exactitude"] for r in tous),
                    "R@5": mean(r["recall_at_5"] for r in sub if r["categorie"] == "documentaire"),
                    "citations": mean(r["citations_correctes"] for r in tous),
                    "fidélité": mean(r["fidelite_moy"] for r in fid if r["niveau"] == str(lvl) and r["modele"] == name),
                    "outils": mean(r["outils_ok"] for r in tous),
                    "pass^3 multi": mean(r["pass_k"] for r in pk if r["niveau"] == str(lvl) and r["modele"] == name and r["categorie"] == "multi_etapes"),
                    "latence s": mean(r["latence_moy_s"] for r in tous),
                    "tokens in": mean(r["tokens_entree_moy"] for r in tok),
                    "tokens out": mean(r["tokens_sortie_moy"] for r in tok)}
            for k, c in cats.items():
                line[k] = mean(r["exactitude"] for r in sub if r["categorie"] == c)
            print(f"{lvl:<4} " + " | ".join(str(line[c]) for c in cols))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--level", type=int)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--tag", default="", help="étiquette de version, ex. v2")
    p.add_argument("--rescore", action="store_true")
    p.add_argument("--tableau", action="store_true", help="tableau principal du rapport")
    p.add_argument("--compare", type=int, nargs=2, metavar=("A", "B"))
    p.add_argument("--model", default="", help="pour --compare : modèle et étiquette, ex. qwen2.5:7b@v2")
    args = p.parse_args()
    if args.check:
        check()
    elif args.compare:
        compare(*args.compare, model=args.model)
    elif args.tableau:
        tableau()
    elif args.rescore:
        rescore()
    elif args.level is not None:
        run_level(args.level, args.runs, args.tag)
    else:
        p.print_help()
